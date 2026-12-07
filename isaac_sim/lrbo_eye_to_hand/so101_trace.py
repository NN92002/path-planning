"""Position-controlled SO-101 tracing of the fabric preview's inset edge."""
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.spatial import ConvexHull

from edge_tip_path import URDFModel, rotation_axis_angle, transform_points


URDF = Path(__file__).resolve().parents[1] / 'assets' / 'so101' / 'so101_new_calib.urdf'
MOUNT = '/World/SO101'
TCP = 'gripper_frame_link'
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
HEIGHT = 0.001
UR5E_MARGIN = .015
UR5E_PLANNING_MARGIN = UR5E_MARGIN + .003
START_SCAN_STEP = .005
_SUPPORT_VECTORS = np.array([xyz for xyz in product(range(-3, 4), repeat=3)
                             if next((v for v in xyz if v), 0) > 0], dtype=float)
SUPPORT_AXES = np.unique((_SUPPORT_VECTORS / np.linalg.norm(_SUPPORT_VECTORS, axis=1)[:, None]).round(9), axis=0)


def hull_axes(hull):
    return np.unique(hull.equations[:, :3].round(9), axis=0)


class UR5eObstacle:
    """Conservative world bounds for the UR5e links and held gripper."""

    def __init__(self, robot, model, get_base, geometry, *, tool_contact=False, refine_margin=None):
        self.robot, self.model, self.get_base = robot, model, get_base
        self.tool_contact = tool_contact
        self.refine_margin = refine_margin
        self.tool_mask = np.array([name.startswith('robotiq_') for name, _ in geometry])
        self.base = get_base()
        self.joints = np.asarray(robot.get_joint_positions()).copy()
        self.bounds_vertices = []
        self.local_axes = []
        for name, vertices in geometry:
            if tool_contact or refine_margin is not None:
                hull = ConvexHull(vertices)
                self.bounds_vertices.append((name, vertices[hull.vertices]))
                self.local_axes.append(hull_axes(hull))
            else:
                self.bounds_vertices.append((name, np.array(list(product(*zip(vertices.min(0), vertices.max(0)))))))
                self.local_axes.append(np.eye(3))
        self.bounds = self.world_bounds(self.joints, self.base)

    def world_bounds(self, joints, base):
        values = dict(zip(self.robot.dof_names, joints))
        poses = [base @ self.model.pose(name, values) for name, _ in self.bounds_vertices]
        self.clouds = [transform_points(pose, vertices) for pose, (_, vertices) in zip(poses, self.bounds_vertices)]
        self.axes = [axes @ pose[:3, :3].T for pose, axes in zip(poses, self.local_axes)]
        self.support_bounds = {}
        return (np.array([cloud.min(axis=0) for cloud in self.clouds]),
                np.array([cloud.max(axis=0) for cloud in self.clouds]))

    def update(self):
        base = self.get_base()
        joints = np.asarray(self.robot.get_joint_positions())
        joint_drift = np.max(abs(joints - self.joints))
        if not np.allclose(base, self.base, atol=1e-5, rtol=0) or joint_drift > .015:
            raise ValueError(f'UR5e moved from its checked hold pose (joint drift {joint_drift:.3f} rad)')
        self.bounds = self.world_bounds(joints, base)


def sample_line(edge, surface):
    edge = np.asarray(edge, dtype=float)
    if edge.shape != (2, 3) or not np.isfinite(edge).all():
        raise ValueError('Expected two finite 3D endpoints for the inset line')
    xy = edge[:, :2]
    distance = np.linalg.norm(xy[1] - xy[0])
    if distance < 1e-6:
        raise ValueError('The inset line has zero length')
    points = np.linspace(xy[0], xy[1], max(2, int(np.ceil(distance / .002)) + 1))
    z = surface.height_xy(points, bridge_gap=True) + HEIGHT
    if not np.isfinite(z).all():
        raise ValueError('The inset line extends outside the tabletop')
    return np.column_stack((points, z))


class TracePlanner:
    def __init__(self, surface, base):
        self.surface = surface
        self.base = base
        self.model = URDFModel(URDF)
        self.transforms = {}
        for frame, joint in self.model.joints.items():
            axis = (np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                    if joint.get('type') == 'revolute' else None)
            self.transforms[frame] = (joint.find('parent').get('link'), self.model.origin(joint),
                                      joint.get('name'), axis)
        limits = {joint.get('name'): joint.find('limit') for joint in self.model.joints.values()}
        self.bounds = tuple(np.array([float(limits[name].get(side)) for name in JOINTS])
                            for side in ('lower', 'upper'))
        geometry = self.model.collision_vertices()
        base_cloud = transform_points(base, dict(geometry)['base_link'])
        self.base_bounds = np.stack((base_cloud.min(axis=0), base_cloud.max(axis=0)))
        self.meshes = []
        self.mesh_axes = []
        for name, vertices in geometry:
            if name != 'base_link':
                hull = ConvexHull(vertices)
                self.meshes.append((name, vertices[hull.vertices]))
                self.mesh_axes.append(hull_axes(hull))
        fixed_jaw = dict(self.meshes)['gripper_link']
        jaw_in_tcp = transform_points(np.linalg.inv(self.model.pose(TCP, {}))
                                      @ self.model.pose('gripper_link', {}), fixed_jaw)
        # The CAD jaw extends beyond the nominal URDF tool frame.
        distal = jaw_in_tcp[:, 2]
        self.tip = jaw_in_tcp[distal >= distal.max() - .0001].mean(axis=0)
        frame = TCP
        reach = np.linalg.norm(self.tip)
        while frame in self.model.joints:
            joint = self.model.joints[frame]
            reach += np.linalg.norm(self.model.origin(joint)[:3, 3])
            frame = joint.find('parent').get('link')
        self.reach = reach
        self.obstacle = None

    def poses(self, arm, jaw=0.):
        """Share parent-link transforms across FK queries at one joint state."""
        values = dict(zip(JOINTS, arm))
        values['gripper'] = jaw
        cache = {}

        def pose(frame):
            if frame not in cache:
                if frame not in self.transforms:
                    cache[frame] = self.base
                else:
                    parent, origin, name, axis = self.transforms[frame]
                    matrix = pose(parent) @ origin
                    angle = values.get(name, 0.)
                    if axis is not None and angle:
                        matrix[:3, :3] = matrix[:3, :3] @ rotation_axis_angle(axis, angle)
                    cache[frame] = matrix
            return cache[frame]

        return pose

    def tip_position(self, pose):
        tcp = pose(TCP)
        return tcp[:3, :3] @ self.tip + tcp[:3, 3]

    def point(self, arm):
        return self.tip_position(self.poses(arm))

    def clearance(self, arm, jaw, *, pose=None, contact_link=None, contact_links=(), contact_allowance=.001,
                  allow_tool_contact=False, refine_margin=None):
        if pose is None:
            pose = self.poses(arm, jaw)
        clouds = [transform_points(pose(name), vertices)
                  for name, vertices in self.meshes]
        cloud = np.concatenate(clouds)
        height = self.surface.height_xy(cloud[:, :2])
        if contact_link is not None:
            contact_links = (contact_link, *contact_links)
        if contact_links:
            start = 0
            for name, vertices in self.meshes:
                if name in contact_links:
                    height[start:start + len(vertices)] -= contact_allowance
                start += len(vertices)
        inside = np.isfinite(height)
        table = float(np.min(cloud[inside, 2] - height[inside], initial=np.inf))
        if self.obstacle is None:
            return table, np.inf
        fixed_axes = refine_margin is None and self.obstacle.refine_margin is not None
        if refine_margin is None:
            refine_margin = self.obstacle.refine_margin
        base_lo, base_hi = self.base_bounds
        base_cloud = np.array(list(product(*zip(base_lo, base_hi)))) if refine_margin is not None else self.base_bounds
        clouds.append(base_cloud)
        lo = np.array([points.min(axis=0) for points in clouds])
        hi = np.array([points.max(axis=0) for points in clouds])
        ur_lo, ur_hi = self.obstacle.bounds
        separation = np.maximum(lo[:, None, :] - ur_hi, ur_lo - hi[:, None, :])
        gaps = np.max(separation, axis=2)
        if allow_tool_contact and self.obstacle.tool_contact:
            jaws = [i for i, (name, _) in enumerate(self.meshes)
                    if name in ('gripper_link', 'moving_jaw_so101_v1_link')]
            gaps[np.ix_(jaws, self.obstacle.tool_mask)] = np.inf
        if fixed_axes:
            # Separation along any unit direction is a conservative lower bound.
            # Shared directions let each link's support interval serve all close pairs.
            so_support = {}
            ur_support = self.obstacle.support_bounds
            for i, j in np.argwhere(gaps < refine_margin):
                if i not in so_support:
                    projected = clouds[i] @ SUPPORT_AXES.T
                    so_support[i] = projected.min(axis=0), projected.max(axis=0)
                if j not in ur_support:
                    projected = self.obstacle.clouds[j] @ SUPPORT_AXES.T
                    ur_support[j] = projected.min(axis=0), projected.max(axis=0)
                a_lo, a_hi = so_support[i]
                b_lo, b_hi = ur_support[j]
                gaps[i, j] = max(gaps[i, j], (a_lo - b_hi).max(), (b_lo - a_hi).max())
        elif refine_margin is not None:
            for i, j in np.argwhere(gaps < refine_margin):
                a, b = clouds[i], self.obstacle.clouds[j]
                a_axes = (self.mesh_axes[i] @ pose(self.meshes[i][0])[:3, :3].T if i < len(self.meshes)
                          else np.eye(3))
                axes = np.vstack((a_axes, self.obstacle.axes[j]))
                ap, bp = a @ axes.T, b @ axes.T
                projected_gap = np.maximum(ap.min(axis=0) - bp.max(axis=0), bp.min(axis=0) - ap.max(axis=0))
                gaps[i, j] = max(gaps[i, j], projected_gap.max())
        return table, float(gaps.min())

    def first_approach_overlap(self, joints, jaw, descent_start):
        obstacle = self.obstacle
        if obstacle is None:
            raise ValueError('The approach preview needs a held UR5e')
        ur_clouds = zip((name for name, _ in obstacle.bounds_vertices), obstacle.clouds)
        ur_hulls = [(name, vertices.min(axis=0), vertices.max(axis=0), ConvexHull(vertices).equations)
                    for name, vertices in ur_clouds]
        def overlap_at(arm):
            pose = self.poses(arm, jaw)
            for name, vertices in self.meshes:
                cloud = transform_points(pose(name), vertices)
                low, high = cloud.min(axis=0), cloud.max(axis=0)
                for ur_name, ur_low, ur_high, ur_planes in ur_hulls:
                    if np.any(low > ur_high) or np.any(ur_low > high):
                        continue
                    planes = np.vstack((ConvexHull(cloud).equations, ur_planes))
                    constraints = np.column_stack((planes[:, :3], np.ones(len(planes))))
                    fit = linprog([0., 0., 0., -1.], A_ub=constraints, b_ub=-planes[:, 3],
                                  bounds=((None, None), (None, None), (None, None), (0., None)),
                                  method='highs')
                    if fit.success and fit.x[3] >= .0002:
                        return dict(so101_link=name, ur5e_link=ur_name,
                                    overlap_world_m=fit.x[:3].tolist(),
                                    overlap_radius_m=float(fit.x[3]))
            return None

        end_overlap = overlap_at(joints[-1])
        for index, (last, goal) in enumerate(zip(joints, joints[1:])):
            count = max(2, int(np.ceil(np.max(abs(goal - last)) / .006)) + 1)
            for arm in np.linspace(last, goal, count)[:-1]:
                overlap = overlap_at(arm)
                if overlap is not None:
                    return dict(overlap, phase='transfer' if index <= descent_start else 'descent',
                                waypoint=index, tip_world_m=self.point(arm).tolist(),
                                joints_rad=arm.tolist(), surface_start_overlap=end_overlap)
        raise ValueError('No mesh overlap detected on the approach to the tabletop start')

    def check(self, arm, jaw):
        table, other_arm = self.clearance(arm, jaw)
        if table < .00025:
            raise ValueError('SO-101 motion intersects the tabletop')
        if other_arm < UR5E_PLANNING_MARGIN:
            raise ValueError('SO-101 motion enters the UR5e collision margin')

    def solutions(self, target, previous, jaw, extra_seeds=(), *, continuous=False):
        lower, upper = self.bounds

        # Position leaves two joint-space degrees of freedom. Bias retries
        # toward different elbow and wrist poses while holding the same XYZ.
        offsets = np.array([[0, -.25, .40, -.20, 0], [0, .25, -.40, .20, 0],
                            [0, 0, .20, -.20, .65], [0, 0, -.20, .20, -.65],
                            [0, -.55, .80, -.40, .45], [0, .55, -.80, .40, -.45]])
        seeds = np.clip(np.vstack((previous, *extra_seeds, previous + offsets)), lower, upper)
        accepted = []
        for seed in seeds:
            def residual(q):
                pose = self.poses(q, jaw)
                table, other_arm = self.clearance(q, jaw, pose=pose)
                return np.r_[(self.tip_position(pose) - target) * 1000.0,
                             min(0.0, table - .0007) * 1500.0,
                             min(0.0, other_arm - UR5E_PLANNING_MARGIN - .001) * 1500.0,
                             (q - seed) * .15]

            solution = least_squares(residual, seed, bounds=self.bounds,
                                     max_nfev=55).x
            if (np.linalg.norm(self.point(solution) - target) > .00015
                    or any(np.max(abs(solution - other)) < .015 for other in accepted)):
                continue
            try:
                if continuous:
                    self.check_path(jaw, (previous, solution), cartesian=True)
                else:
                    self.check(solution, jaw)
            except ValueError:
                continue
            accepted.append(solution)
            yield solution

    def solve(self, target, previous, jaw, *, continuous=False):
        solution = next(self.solutions(target, previous, jaw, continuous=continuous), None)
        if solution is not None:
            return solution
        raise ValueError(f'no collision-clear IK at XYZ {np.round(target, 4).tolist()} m')

    def plan(self, edge, arm, jaw, fixed_start=False):
        line = sample_line(edge, self.surface)
        if np.max(np.linalg.norm(line - self.base[:3, 3], axis=1)) > self.reach:
            raise ValueError(f'The full inset line is outside SO-101 reach from its current mount '
                             f'(kinematic upper bound {self.reach * 1000:.0f} mm)')
        self.check(arm, jaw)
        if fixed_start:
            return self.plan_from_endpoint(line, arm, jaw)
        if np.linalg.norm(line[-1] - self.point(arm)) < np.linalg.norm(line[0] - self.point(arm)):
            line = line[::-1]
        try:
            return self.plan_from_endpoint(line, arm, jaw)
        except ValueError:
            return self.plan_from_endpoint(line[::-1], arm, jaw)

    def plan_away_from_ur5e(self, edge, arm, jaw):
        """Choose the first clear start while searching away from the UR5e base."""
        self.check(arm, jaw)
        edge = np.asarray(edge, dtype=float)
        sample_line(edge, self.surface)
        origin = self.obstacle.base[:2, 3]
        if np.linalg.norm(edge[0, :2] - origin) > np.linalg.norm(edge[1, :2] - origin):
            edge = edge[::-1]
        direction = edge[1] - edge[0]
        length = np.linalg.norm(direction[:2])
        fraction = np.clip((origin - edge[0, :2]) @ direction[:2] / length**2, 0., 1.)
        nearest = edge[0] + fraction * direction
        remainder = (1. - fraction) * length
        last_error = 'No remaining segment of at least 5 mm'
        for skipped in np.arange(0., remainder - START_SCAN_STEP + 1e-9, START_SCAN_STEP):
            start = nearest + skipped * direction / length
            line = sample_line([start, edge[1]], self.surface)
            if np.max(np.linalg.norm(line - self.base[:3, 3], axis=1)) > self.reach:
                last_error = 'Remaining segment is outside SO-101 reach'
                continue
            lower, upper = self.obstacle.bounds
            if np.any(np.all((line[0] >= lower - UR5E_PLANNING_MARGIN)
                             & (line[0] <= upper + UR5E_PLANNING_MARGIN), axis=1)):
                last_error = 'Candidate start is inside the UR5e collision margin'
                continue
            try:
                joints, points, descent_start = self.plan_from_endpoint(line, arm, jaw)
            except ValueError as error:
                last_error = str(error)
                continue
            return joints, points, descent_start, line[0], skipped
        raise ValueError(f'No collision-clear start along the inset line (5 mm search). {last_error}')

    def plan_from_endpoint(self, line, arm, jaw):
        seeds = ([0, -.8, 1.3, .7, 0], [0, -1.2, 1.1, 1.1, 0],
                 [0, .8, -1.3, -.7, 0], [0, 1.2, -1.5, -.5, 1.4],
                 [0, -.8, 1.5, 1., -1.4], np.zeros(len(JOINTS)))
        last_error = f'no collision-clear IK at XYZ {line[0].round(4).tolist()} m'
        for first in self.solutions(line[0], arm, jaw, seeds):
            try:
                return self.plan_from_posture(line, arm, jaw, first)
            except ValueError as error:
                last_error = str(error)
        raise ValueError(last_error)

    def approach_to_line(self, target, arm, jaw, first):
        lift_points = np.linspace(target, target + [0, 0, .085], 44)
        lift = [first]
        approach_path = None
        approach_error = None
        for point in lift_points[1:]:
            lift.append(self.solve(point, lift[-1], jaw, continuous=True))
            if len(lift) not in (14, 29, 44):
                continue
            try:
                approach_path = self.transfer(arm, lift[-1], jaw)
            except ValueError as error:
                approach_error = error
            else:
                break
        if approach_path is None:
            raise ValueError(f'No clear transfer to the vertical start: {approach_error}')
        descent_start = len(approach_path) - 1
        points = [self.point(q) for q in approach_path]
        joints = approach_path + lift[-2::-1]
        points.extend(lift_points[len(lift)-2::-1])
        return joints, points, descent_start

    def plan_from_posture(self, line, arm, jaw, first):
        joints, points, descent_start = self.approach_to_line(line[0], arm, jaw, first)
        for target in line[1:]:
            solution = self.solve(target, joints[-1], jaw, continuous=True)
            joints.append(solution)
            points.append(target)
        commands = joints[:descent_start + 1]
        targets = points[:descent_start + 1]
        for start, end, target in zip(joints[descent_start:], joints[descent_start + 1:],
                                      points[descent_start + 1:]):
            count = max(1, int(np.ceil(np.max(abs(end - start)) / .015)))
            for intermediate in np.linspace(start, end, count + 1)[1:-1]:
                commands.append(intermediate)
                targets.append(self.point(intermediate))
            commands.append(end)
            targets.append(target)
        return np.asarray(commands), np.asarray(targets), descent_start

    def transfer(self, arm, hover, jaw):
        # Try passing on either side of the obstacle before increasing hover height.
        detours = [(arm, hover)]
        if self.obstacle is not None:
            for turn in (-.5, .5):
                staging = arm.copy()
                staging[0] = np.clip(staging[0] + turn, self.bounds[0][0], self.bounds[1][0])
                detours.append((arm, staging, hover))
        for route in detours:
            trial = [arm]
            for start, end in zip(route, route[1:]):
                count = max(2, int(np.ceil(np.max(abs(end - start)) / .015)) + 1)
                trial.extend(np.linspace(start, end, count)[1:])
            try:
                self.check_path(jaw, trial)
            except ValueError as error:
                last_error = error
                continue
            return trial[1:]
        raise last_error

    def check_path(self, jaw, joints, *, cartesian=False):
        self.check(joints[0], jaw)
        for start, end in zip(joints, joints[1:]):
            count = max(5, int(np.ceil(np.max(abs(end - start)) / .008)) + 1)
            samples = np.linspace(start, end, count)[1:]
            if cartesian:
                expected = np.linspace(self.point(start), self.point(end), count)[1:]
                if any(np.linalg.norm(self.point(q) - point) > .0005 for q, point in zip(samples, expected)):
                    raise ValueError('SO-101 posture transition leaves the Cartesian path')
            for sample in samples:
                self.check(sample, jaw)


class SO101Trace:
    def __init__(self, scene, world, stage, status, *, waypoint_dwell=.12, precise_dwell=None, bias_gain=.3):
        self.world = world
        self.robot = scene.so101
        self.status = status
        self.waypoint_dwell = waypoint_dwell
        self.precise_dwell = waypoint_dwell if precise_dwell is None else precise_dwell
        self.bias_gain = bias_gain
        self.planner = TracePlanner(scene.fabric_surface, scene.get_prim_world_matrix(stage, MOUNT))
        self.arm_indices = [self.robot.dof_names.index(name) for name in JOINTS]
        self.jaw_index = self.robot.dof_names.index('gripper')
        self.active = False

    def start(self, edge, obstacle=None, fixed_start=False, search_from_ur5e=False, save_path=None):
        current = self.robot.get_joint_positions()[0]
        self.planner.obstacle = obstacle
        self.jaw = float(current[self.jaw_index])
        arm = current[self.arm_indices]
        message = 'SO-101 tracing the inset edge at tabletop +1 mm'
        if search_from_ur5e:
            if obstacle is None:
                raise ValueError('UR5e collision geometry is required to choose a start')
            self.joints, self.points, self.descent_start, start, skipped = (
                self.planner.plan_away_from_ur5e(edge, arm, self.jaw))
            message += f'; start XY={start[:2].round(4).tolist()} m, skipped {skipped * 1000:.0f} mm'
        else:
            self.joints, self.points, self.descent_start = self.planner.plan(
                edge, arm, self.jaw, fixed_start=fixed_start)
        if save_path is not None:
            self.save(save_path, arm, edge)
        self.begin(current, message)

    def save(self, path, arm, edge):
        surface = self.planner.surface
        data = dict(version=1, joint_names=JOINTS, mount=self.planner.base.tolist(),
                    surface_seed=int(surface.source.seed), surface_seam_scale=surface.seam_scale,
                    surface_center=surface.center.tolist(), surface_z=surface.nominal_z,
                    initial_arm=arm.tolist(), jaw=self.jaw, edge=np.asarray(edge).tolist(),
                    joints=self.joints.tolist(), points=self.points.tolist(), descent_start=self.descent_start)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            json.dump(data, stream, allow_nan=False)
        pending.replace(path)
        print(f'SO-101 joint route saved: {path}', flush=True)

    def replay(self, path, obstacle):
        with Path(path).open() as stream:
            data = json.load(stream)
        surface = self.planner.surface
        if (data['version'] != 1 or tuple(data['joint_names']) != JOINTS
                or data['surface_seed'] != surface.source.seed
                or not np.isclose(data['surface_seam_scale'], surface.seam_scale)
                or not np.allclose(data['surface_center'], surface.center)
                or not np.isclose(data['surface_z'], surface.nominal_z)
                or not np.allclose(data['mount'], self.planner.base, atol=1e-5, rtol=0)):
            raise ValueError('Saved route belongs to a different mount or tabletop')
        current = self.robot.get_joint_positions()[0]
        arm = current[self.arm_indices]
        self.jaw = float(current[self.jaw_index])
        if np.max(abs(arm - data['initial_arm'])) > .015 or abs(self.jaw - data['jaw']) > .015:
            raise ValueError('Return SO-101 to the saved starting pose before replay')
        joints, points = np.asarray(data['joints']), np.asarray(data['points'])
        descent = data['descent_start']
        lower, upper = self.planner.bounds
        if (joints.ndim != 2 or joints.shape[1] != len(JOINTS) or points.shape != (len(joints), 3)
                or not isinstance(descent, int) or not 0 <= descent < len(joints)
                or not np.isfinite(joints).all() or not np.isfinite(points).all()
                or np.any(joints < lower) or np.any(joints > upper)):
            raise ValueError('Invalid saved SO-101 waypoints')
        self.planner.obstacle = obstacle
        self.planner.check_path(self.jaw, np.vstack((arm, joints)))
        self.joints, self.points, self.descent_start = joints, points, descent
        self.begin(current, 'SO-101 replaying saved joint route')

    def begin(self, current, message):
        self.result = None
        self.index = 0
        self.target = current.copy()
        self.bias = np.zeros(len(JOINTS))
        self.active = True
        self.command()
        self.status(message)

    def command(self):
        self.apply_setpoint()
        self.command_time = float(self.world.current_time)
        self.last_correction = self.command_time

    def apply_setpoint(self):
        self.target[self.arm_indices] = np.clip(self.joints[self.index] + self.bias, *self.planner.bounds)
        self.robot.set_joint_position_targets(self.target[None, :])

    def tick(self):
        current = self.robot.get_joint_positions()[0]
        arm = current[self.arm_indices]
        obstacle = self.planner.obstacle
        if obstacle is not None:
            try:
                obstacle.update()
            except ValueError as error:
                self.stop(f'SO-101 stopped: {error}')
                return
        table, other_arm = self.planner.clearance(arm, current[self.jaw_index])
        if other_arm < UR5E_MARGIN:
            self.stop('SO-101 stopped: UR5e collision margin reached')
            return
        if table < 0:
            self.stop('SO-101 stopped: table clearance lost')
            return
        elapsed = float(self.world.current_time) - self.command_time
        if elapsed < 0 or elapsed > 1.5:
            self.stop('SO-101 stopped: waypoint tracking tolerance not reached')
            return
        precise = self.index >= self.descent_start
        if elapsed < (self.precise_dwell if precise else self.waypoint_dwell):
            return
        error = abs(self.planner.point(arm) - self.points[self.index])
        tolerance = [.00035, .00035, .00020] if precise else [.002, .002, .0015]
        if np.any(error > tolerance):
            now = float(self.world.current_time)
            if now - self.last_correction >= .05:
                # Correct steady-state load error while keeping joint targets bounded.
                residual = self.joints[self.index] - arm
                self.bias = np.clip(self.bias + self.bias_gain * residual, -.015, .015)
                self.apply_setpoint()
                self.last_correction = now
            return
        self.index += 1
        if self.index == len(self.joints):
            self.active = False
            self.result = 'SO-101 inset trace complete'
            self.status(self.result)
            return
        self.command()

    def stop(self, message):
        self.active = False
        self.result = message
        if hasattr(self.robot, 'hold_position'):
            self.robot.hold_position()
        else:
            self.robot.set_joint_position_targets(self.robot.get_joint_positions())
        self.status(message)
