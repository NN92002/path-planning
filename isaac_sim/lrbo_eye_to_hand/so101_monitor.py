"""Bounded telemetry collection, independent ground truth and asynchronous CSV."""
from collections import deque
import csv
from datetime import datetime
import json
from queue import Empty, Full, Queue
from threading import Event, Thread
import time

import numpy as np

from so101_force import RigidDynamics, VerticalForceEstimator
from so101_motor import MOTORS, MotorObservation
from so101_trace import URDF
from edge_tip_path import URDFModel


class ExperimentWriter:
    def __init__(self, folder, metadata):
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        (folder / 'settings.json').write_text(json.dumps(metadata, indent=2))
        self.queue = Queue(maxsize=8192)
        self.closed = Event()
        self.dropped = 0
        self.error = None
        self.thread = Thread(target=self.write, name='so101-csv', daemon=True)
        self.thread.start()

    def push(self, observation, truth):
        try:
            self.queue.put_nowait((observation, truth))
        except Full:
            self.dropped += 1

    def write(self):
        try:
            count = absolute = squared = peak = 0.
            wrist_count = wrist_abs = wrist_squared = wrist_peak = 0.
            with (self.folder / 'motor_observations.csv').open('w', newline='') as obs, (
                    self.folder / 'physx_truth.csv').open('w', newline='') as truth:
                writers = None
                while not self.closed.is_set() or not self.queue.empty():
                    try:
                        records = self.queue.get(timeout=.2)
                    except Empty:
                        continue
                    if writers is None:
                        writers = [csv.DictWriter(file, fieldnames=list(row)) for file, row in zip((obs, truth), records)]
                        for writer in writers:
                            writer.writeheader()
                    for writer, row in zip(writers, records):
                        writer.writerow(row)
                    error = records[1]['fz_error_n']
                    if np.isfinite(error):
                        error = float(error)
                        count += 1
                        absolute += abs(error)
                        squared += error ** 2
                        peak = max(peak, abs(error))
                    wrist_error = records[1].get('wrist_error_n', np.nan)
                    if np.isfinite(wrist_error):
                        wrist_error = float(wrist_error)
                        wrist_count += 1
                        wrist_abs += abs(wrist_error)
                        wrist_squared += wrist_error ** 2
                        wrist_peak = max(wrist_peak, abs(wrist_error))
            (self.folder / 'summary.json').write_text(json.dumps({
                'dropped_csv_samples': self.dropped, 'matched_fz_samples': int(count),
                'full_recording_mae_n': absolute / count if count else None,
                'full_recording_rmse_n': (squared / count) ** .5 if count else None,
                'full_recording_max_error_n': peak if count else None,
                'matched_wrist_samples': int(wrist_count),
                'full_recording_wrist_mae_n': wrist_abs / wrist_count if wrist_count else None,
                'full_recording_wrist_rmse_n': (wrist_squared / wrist_count) ** .5 if wrist_count else None,
                'full_recording_wrist_max_error_n': wrist_peak if wrist_count else None,
            }, indent=2))
        except OSError as error:
            self.error = str(error)


class ContactTruth:
    def __init__(self, stage, surface, link, *, ur5e_root=None):
        from isaacsim.core.api.sensors import RigidContactView
        from pxr import UsdPhysics

        names = ('gripper_link', 'moving_jaw_so101_v1_link')
        bodies = {p.GetName(): str(p.GetPath()) for p in stage.Traverse()
                  if str(p.GetPath()).startswith('/World/SO101/') and p.GetName() in names
                  and p.HasAPI(UsdPhysics.RigidBodyAPI)}
        if not all(name in bodies for name in names):
            raise ValueError(f'Expected both SO-101 jaw contact bodies, found {bodies}')
        self.views = [RigidContactView(prim_paths_expr=bodies[name], filter_paths_expr=list(surface.paths),
                                       disable_stabilization=False)
                      for name in (link, next(name for name in names if name != link))]

        self.ur5e_views = []
        if ur5e_root is not None:
            ur5e_bodies = [str(prim.GetPath()) for prim in stage.Traverse()
                           if str(prim.GetPath()).startswith(str(ur5e_root) + '/')
                           and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
            if not ur5e_bodies:
                raise ValueError('No UR5e collision bodies found for contact monitoring')
            self.ur5e_views = [RigidContactView(prim_paths_expr=bodies[name], filter_paths_expr=ur5e_bodies,
                                              disable_stabilization=False) for name in names]

    def initialize(self):
        from isaacsim.core.simulation_manager import SimulationManager

        sim = SimulationManager.get_physics_sim_view()
        for view in self.views:
            view.initialize(sim)
        for view in self.ur5e_views:
            view.initialize(sim)

    def sample_ur5e(self, dt):
        if not self.ur5e_views:
            return None
        force = np.zeros(3)
        for view in self.ur5e_views:
            values = view.get_contact_force_matrix(dt=dt) if view.is_physics_handle_valid() else None
            if values is None or not np.size(values):
                return np.full(3, np.nan)
            force += np.asarray(values).reshape(-1, 3).sum(axis=0)
        return force

    def sample(self, dt):
        # Normal contact in world coordinates, excluding tangential friction.
        forces = []
        for view in self.views:
            values = view.get_contact_force_matrix(dt=dt) if view.is_physics_handle_valid() else None
            if values is None or not np.size(values):
                return np.full((2, 3), np.nan)
            forces.append(np.asarray(values).reshape(-1, 3).sum(axis=0))
        return np.asarray(forces)


class WristReaction:
    """Simulated wrist joint reaction, kept out of the motor estimator."""

    def __init__(self, robot, mount_rotation):
        self.robot = robot
        self.mount_rotation = mount_rotation
        self.model = URDFModel(URDF)
        self.reset()

    def reset(self):
        self.tare = None
        self.samples = []
        self.started = None
        self.reference_pose = None

    def sample(self, observation):
        reading = self.robot.get_measured_joint_forces(joint_names=['wrist_roll'])
        wrench = np.asarray(reading, dtype=float)
        if wrench.size != 6 or not np.isfinite(wrench).all():
            return np.nan, np.nan
        q = dict(zip(MOTORS, observation.position))
        # Imported wrist_roll localRot1 is identity relative to gripper_link.
        rotation = self.mount_rotation @ self.model.pose('gripper_link', q)[:3, :3]
        raw = float(rotation[2] @ wrench.reshape(6)[:3])
        if self.tare is None:
            # Position stability is less sensitive to the velocity sample's
            # phase within a PhysX substep.
            if self.reference_pose is None or np.max(abs(observation.position - self.reference_pose)) > .0025:
                self.samples.clear()
                self.reference_pose = observation.position.copy()
                self.started = observation.time
            self.samples.append(raw)
            if observation.time - self.started >= .6:
                self.tare = float(np.mean(self.samples))
                self.samples.clear()
        return raw, (self.tare - raw) if self.tare is not None else np.nan


class MotorMonitor:
    def __init__(self, servo, config, base, root, settings):
        self.servo, self.p, self.root = servo, config, root
        self.model = RigidDynamics(base[:3, :3], config['contact_jaw'])
        self.estimator = VerticalForceEstimator(self.model, config)
        self.wrist = WristReaction(servo.robot, base[:3, :3])
        self.settings = settings | {'motor': config, 'joint_order': MOTORS, 'mount': base.tolist(),
                                    'truth_definition': 'substep-averaged table normal force on both jaw links in world axes',
                                    'wrist_definition': 'wrist_roll world Z reaction, first 0.6 s stationary tare minus raw',
                                    'contact_link': self.model.contact_link, 'contact_point_local_m': self.model.tip_local.tolist()}
        self.rows = deque(maxlen=int(config['acquisition_hz'] * 60) + 2)
        self.truth_rows = deque(maxlen=self.rows.maxlen)
        self.writer = None
        self.retired_writers = []
        self.phase = 'fabric_trace'
        self.epoch = -1
        self.reset()

    def reset(self, now=0.):
        self.epoch += 1
        self.estimator.reset()
        self.wrist.reset()
        self.rows.clear()
        self.truth_rows.clear()
        self.next_sample = self.next_estimate = now
        self.last_sample = self.last_estimate = None
        self.last_wall_sample = None
        self.missed_samples = 0
        self.force_control = {}
        self.trace_planner = None
        self.current_integral = np.zeros(len(MOTORS))
        self.current_interval = 0.
        self.contact_integral = np.zeros((2, 3))
        self.contact_interval = 0.
        self.contact_peak = 0.
        self.ur5e_integral = np.zeros(3)
        self.ur5e_peak = 0.

    def start_recording(self):
        if self.writer is None:
            self.retired_writers = [writer for writer in self.retired_writers if writer.thread.is_alive()]
            folder = self.root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            self.writer = ExperimentWriter(folder, self.settings)
            print(f'SO-101 telemetry recording: {folder}', flush=True)

    def stop_recording(self):
        if self.writer is not None:
            self.writer.closed.set()
            self.retired_writers.append(self.writer)
            self.writer = None

    def close(self):
        self.stop_recording()
        for writer in self.retired_writers:
            writer.thread.join(timeout=5)
            if writer.error:
                print(f'SO-101 CSV error: {writer.error}', flush=True)

    def sample(self, now, dt, truth_source):
        last = self.servo.observation
        if last is None:
            return
        voltage = self.p['supply_v'] * last.estimated_load_raw / self.p['load_full_scale_raw']
        direction = np.sign(voltage - self.p['ke_effective_v_per_rad_s'] * last.velocity)
        self.current_integral += dt * direction * last.reported_current
        self.current_interval += dt
        contact = truth_source.sample(dt)
        self.contact_integral += dt * contact
        self.contact_interval += dt
        self.contact_peak = float(np.maximum(self.contact_peak, contact[:, 2].sum()))
        arm_contact = truth_source.sample_ur5e(dt)
        if arm_contact is not None:
            self.ur5e_integral += dt * arm_contact
            self.ur5e_peak = float(np.maximum(self.ur5e_peak, np.linalg.norm(arm_contact)))
        if now + 1e-7 < self.next_sample:
            return
        interval = 1 / self.p['acquisition_hz']
        if self.last_sample is not None:
            self.missed_samples += max(0, int((now - self.last_sample + 1e-7) / interval) - 1)
        self.next_sample = now + interval
        start = time.perf_counter()
        # The previous command acted over the interval ending at the new measured state.
        q = self.servo.robot.get_joint_positions()[0, self.servo.order]
        dq = self.servo.robot.get_joint_velocities()[0, self.servo.order]
        observation = MotorObservation(now, last.target, q, dq, last.reported_current, last.estimated_load_raw)
        estimate = None
        if now + 1e-7 >= self.next_estimate:
            self.next_estimate = now + 1 / self.p['estimation_hz']
            estimate = self.estimator.sample(observation, signed_current=self.current_integral / self.current_interval)
            self.current_integral.fill(0.)
            self.current_interval = 0.
        latency = (time.perf_counter() - start) * 1000 if estimate else np.nan
        rate = 1 / (now - self.last_sample) if self.last_sample is not None and now > self.last_sample else np.nan
        self.last_sample = now
        estimate_rate = np.nan
        if estimate:
            if self.last_estimate is not None:
                estimate_rate = 1 / (now - self.last_estimate)
            self.last_estimate = now
        jaws = self.contact_integral / self.contact_interval
        truth = jaws.sum(axis=0)
        contact_peak = self.contact_peak
        ur5e_force = self.ur5e_integral / self.contact_interval
        ur5e_peak = self.ur5e_peak
        self.ur5e_integral.fill(0.)
        self.ur5e_peak = 0.
        self.contact_integral.fill(0.)
        self.contact_interval = self.contact_peak = 0.
        wrist_raw, wrist_fz = self.wrist.sample(observation)
        wall = time.monotonic()
        wall_rate = 1 / (wall - self.last_wall_sample) if self.last_wall_sample is not None else np.nan
        self.last_wall_sample = wall
        base = dict(epoch=self.epoch, simulation_s=now, wall_unix_s=time.time())
        row = dict(base, phase=self.phase, acquisition_hz=rate, estimation_hz=estimate_rate,
                   wall_acquisition_hz=wall_rate, acquisition_missed=self.missed_samples,
                   estimation_latency_ms=latency,
                   force_target_n=self.force_control.get("target", np.nan),
                   force_z_offset_m=self.force_control.get("offset", np.nan),
                   force_feedback_n=self.force_control.get("feedback", np.nan),
                   ur5e_margin_m=self.force_control.get("ur5e_margin", np.nan),
                   force_parallel_n=self.force_control.get("parallel_force", np.nan),
                   ur5e_virtual_force_n=self.force_control.get("proximity_force", np.nan),
                   ur5e_parallel_force_n=self.force_control.get("ur5e_parallel_force", np.nan),
                   force_xy_offset_m=self.force_control.get("xy_offset", np.nan))
        tip_z = command_z = table_z = np.nan
        if self.trace_planner is not None:
            tip = self.trace_planner.point(q[:5])
            tip_z = float(tip[2])
            command_z = float(self.trace_planner.point(last.target[:5])[2])
            table_z = float(self.trace_planner.surface.height_xy(tip[None, :2])[0])
        row.update(tip_world_z_m=tip_z, command_world_z_m=command_z,
                   table_world_z_m=table_z, tip_table_gap_m=tip_z - table_z)
        values = dict(self.servo.telemetry, target_rad=last.target, position_rad=q, velocity_rad_s=dq,
                      position_error_rad=last.target-q,
                      reported_current_a=last.reported_current, estimated_load_raw=last.estimated_load_raw,
                      estimated_load_pct=last.estimated_load_raw * 100. / self.p['load_full_scale_raw'])
        for key in ('acceleration_rad_s2', 'torque_nm', 'gravity_nm', 'friction_nm', 'inertia_coriolis_nm', 'external_nm'):
            values[key] = estimate[key] if estimate else np.full(6, np.nan)
        for key in ('fx_n', 'fy_n', 'fz_n', 'magnitude_n', 'vertical_jacobian_norm', 'jacobian_rank'):
            row[key] = estimate[key] if estimate else np.nan
        for i, motor in enumerate(MOTORS):
            row[f'{motor}_id'] = i + 1
            row.update({f'{motor}_{key}': data[i] for key, data in values.items()})
        comparison = dict(base, phase=self.phase, truth_normal_fx_n=truth[0],
                          truth_normal_fy_n=truth[1], truth_normal_fz_n=truth[2],
                          truth_primary_jaw_fz_n=jaws[0, 2], truth_other_jaw_fz_n=jaws[1, 2],
                          truth_substep_peak_fz_n=contact_peak,
                          ur5e_truth_fx_n=ur5e_force[0], ur5e_truth_fy_n=ur5e_force[1],
                          ur5e_truth_fz_n=ur5e_force[2], ur5e_truth_peak_n=ur5e_peak,
                          fz_error_n=row['fz_n'] - truth[2],
                          wrist_raw_reaction_fz_n=wrist_raw, wrist_fz_n=wrist_fz,
                          wrist_error_n=wrist_fz - truth[2], estimated_minus_wrist_fz_n=row['fz_n'] - wrist_fz)
        self.rows.append(row)
        self.truth_rows.append(comparison)
        if self.writer is not None:
            self.writer.push(row, comparison)
