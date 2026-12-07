"""URDF inverse dynamics and a vertical-only force estimator without simulator truth."""
import numpy as np

from edge_tip_path import URDFModel, rotation_axis_angle, transform_points
from so101_motor import MOTORS, friction
from so101_trace import TCP, URDF


class RigidDynamics:
    def __init__(self, mount_rotation, contact_jaw):
        model = URDFModel(URDF)
        self.rotation = np.asarray(mount_rotation)
        self.joints = []
        pending = dict(model.joints)
        while pending:
            for frame, joint in tuple(pending.items()):
                parent = joint.find('parent').get('link')
                if parent in pending:
                    continue
                revolute = joint.get('type') == 'revolute'
                index = MOTORS.index(joint.get('name')) if revolute else None
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ') if revolute else None
                self.joints.append((frame, parent, model.origin(joint), index, axis))
                del pending[frame]
        self.bodies = []
        for frame, link in model.links.items():
            inertial = link.find('inertial')
            if frame not in model.joints or inertial is None:
                continue
            origin = model.origin(inertial)
            mass = float(inertial.find('mass').get('value'))
            attrs = inertial.find('inertia').attrib
            tensor = np.array([[float(attrs['i' + ''.join(sorted(a + b))]) for b in 'xyz'] for a in 'xyz'])
            self.bodies.append((frame, origin[:3, 3], mass, origin[:3, :3] @ tensor @ origin[:3, :3].T))
        if contact_jaw not in ('fixed', 'moving'):
            raise ValueError('contact_jaw must be fixed or moving')
        self.contact_link = 'gripper_link' if contact_jaw == 'fixed' else 'moving_jaw_so101_v1_link'
        local = dict(model.collision_vertices())[self.contact_link]
        to_tcp = np.linalg.inv(model.pose(TCP, {})) @ model.pose(self.contact_link, {})
        z = transform_points(to_tcp, local)[:, 2]
        self.tip_local = local[z >= z.max() - .0001].mean(axis=0)

    def evaluate(self, q, dq, ddq):
        """Inverse dynamics via inertial wrenches and their joint projections."""
        zero = np.zeros(3)
        root = (self.rotation, zero, zero, zero, zero, ())
        states, axes, pivots = {}, np.zeros((6, 3)), np.zeros((6, 3))
        cross = np.cross
        for frame, parent, origin, index, axis in self.joints:
            rotation, pos, w, alpha, a, chain = states.get(parent, root)
            offset = rotation @ origin[:3, 3]
            pos = pos + offset
            a = a + cross(alpha, offset) + cross(w, cross(w, offset))
            rotation = rotation @ origin[:3, :3]
            if index is not None:
                direction = rotation @ axis
                axes[index], pivots[index] = direction, pos
                omega = direction * dq[index]
                alpha = alpha + direction * ddq[index] + cross(w, omega)
                w = w + omega
                rotation = rotation @ rotation_axis_angle(axis, q[index])
                chain = (*chain, index)
            states[frame] = rotation, pos, w, alpha, a, chain
        gravity = np.zeros(6)
        dynamic = np.zeros(6)
        for frame, com, mass, inertia in self.bodies:
            rotation, pos, w, alpha, a, chain = states[frame]
            r = rotation @ com
            center = pos + r
            j = list(chain)
            lever = center - pivots[j]
            linear = cross(axes[j], lever)
            mg = np.array([0., 0., mass * 9.81])
            accel = a + cross(alpha, r) + cross(w, cross(w, r))
            iw = rotation @ inertia @ rotation.T
            moment = iw @ alpha + cross(w, iw @ w)
            gravity[j] += linear @ mg
            dynamic[j] += linear @ (mass * accel) + axes[j] @ moment
        rotation, pos, _, _, _, chain = states[self.contact_link]
        point = pos + rotation @ self.tip_local
        jac = np.zeros((3, 6))
        jac[:, list(chain)] = cross(axes[list(chain)], point - pivots[list(chain)]).T
        return gravity, dynamic, jac


class VerticalForceEstimator:
    """Estimate Fz assuming a single resultant at the selected jaw."""

    def __init__(self, model, config):
        self.model, self.config = model, config
        self.reset()

    def reset(self):
        self.previous = None
        self.acceleration = np.zeros(6)
        self.filtered_fz = float('nan')

    def sample(self, observation, *, signed_current=None):
        observation_previous, self.previous = self.previous, observation
        if observation_previous is None or observation.time <= observation_previous.time:
            self.filtered_fz = float('nan')
            return None
        dt = observation.time - observation_previous.time
        p = self.config
        raw_acceleration = (observation.velocity - observation_previous.velocity) / dt
        self.acceleration += -np.expm1(-2 * np.pi * p['acceleration_cutoff_hz'] * dt) * (
            raw_acceleration - self.acceleration)
        grav, dyn, jac = self.model.evaluate(observation.position, observation.velocity, self.acceleration)
        dyn = dyn + p['armature_output_kg_m2'] * self.acceleration
        voltage_proxy = p['supply_v'] * observation.estimated_load_raw / p['load_full_scale_raw']
        current_direction = np.sign(voltage_proxy - p['ke_effective_v_per_rad_s'] * observation.velocity)
        if signed_current is None:
            signed_current = observation.reported_current * current_direction
        motor = p['kt_output_nm_per_a'] * signed_current
        drag = friction(p, observation.velocity)
        residual = grav + dyn + drag - motor
        vertical = jac[2, :5]
        norm = np.linalg.norm(vertical)
        fx = fy = fz = float('nan')
        damping = p['jacobian_damping_m']
        if p.get('separate_horizontal_force'):
            task_jac = jac[:, :5]
            # Fit all translational components so horizontal force cannot
            # project directly into the vertical-only estimate.
            if np.linalg.svd(task_jac, compute_uv=False)[-1] >= p['min_vertical_jacobian_m']:
                fx, fy, fz = np.linalg.solve(task_jac @ task_jac.T + damping**2 * np.eye(3),
                                            task_jac @ residual[:5])
        elif norm >= p['min_vertical_jacobian_m']:
            fz = float(vertical @ residual[:5] / (norm**2 + damping**2))
        if np.isfinite(fz):
            if np.isfinite(self.filtered_fz):
                fz = self.filtered_fz + -np.expm1(-2 * np.pi * p['force_cutoff_hz'] * dt) * (fz - self.filtered_fz)
        self.filtered_fz = fz
        return dict(acceleration_rad_s2=self.acceleration.copy(), torque_nm=motor, gravity_nm=grav,
                    friction_nm=drag, inertia_coriolis_nm=dyn, external_nm=residual,
                    fx_n=float(fx), fy_n=float(fy), fz_n=float(fz), magnitude_n=float(np.linalg.norm([fx, fy, fz])),
                    vertical_jacobian_norm=norm, jacobian_rank=np.linalg.matrix_rank(jac[:, :5]))
