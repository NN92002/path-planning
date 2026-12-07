"""SO-101 takeover from the held endpoint of an executed UR5e fold."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from so101_admittance import (APPROACH_CONTACT_COMPLETE, SO101AdmittanceTrace, SO101ApproachContact,
                             check_transfer_contact, configure_robotiq_contact_material)
from so101_monitor import ContactTruth, MotorMonitor
from so101_motor import IsaacServoAdapter, load_config
from so101_trace import JOINTS, MOUNT, UR5E_PLANNING_MARGIN, TracePlanner, UR5eObstacle


FOLD_REFINEMENT_MARGIN = .027


def check_fold_with_parked_so101(scene, stage, model, geometry, base, names, samples):
    planner = TracePlanner(scene.fabric_surface, scene.get_prim_world_matrix(stage, MOUNT))
    snapshot = SimpleNamespace(dof_names=names, get_joint_positions=lambda: samples[0])
    obstacle = UR5eObstacle(snapshot, model, lambda: base, geometry, refine_margin=FOLD_REFINEMENT_MARGIN)
    planner.obstacle = obstacle
    robot = scene.so101
    parked = robot.get_joint_positions()[0]
    arm = parked[[robot.dof_names.index(name) for name in JOINTS]]
    jaw = float(parked[robot.dof_names.index('gripper')])
    minimum = planner.clearance(arm, jaw)[1]
    for previous, goal in zip(samples, samples[1:]):
        for target in np.linspace(previous, goal, 5)[1:]:
            obstacle.bounds = obstacle.world_bounds(target, obstacle.base)
            minimum = min(minimum, planner.clearance(arm, jaw)[1])
            if minimum < UR5E_PLANNING_MARGIN:
                raise ValueError(f'UR5e fold approaches parked SO-101 within {1000 * minimum:.1f} mm')
    return minimum


class SO101FoldHandoff:
    def __init__(self, scene, world, stage, ur5e_root, status, telemetry_root):
        self.scene, self.world, self.stage, self.status = scene, world, stage, status
        self.ur5e_root = ur5e_root
        config, self.truth = scene.so101_contact_config
        self.truth.initialize()
        scene.so101 = self.servo = IsaacServoAdapter(scene.so101, config)
        surface = scene.fabric_surface
        self.monitor = MotorMonitor(
            self.servo, config, scene.get_prim_world_matrix(stage, MOUNT), telemetry_root,
            dict(physics_backend='CPU PhysX' if getattr(scene, 'fabric_cloth', None) is None else 'GPU PhysX',
                 physics_dt_s=world.get_physics_dt(), rendering_dt_s=world.get_rendering_dt(),
                 surface_seed=int(surface.source.seed), surface_seam_scale=surface.seam_scale))
        self.monitor.phase = 'ur5e_folding'
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = self.trace = None
        self.material_bindings = []
        self.active = False
        self.cancelled = False
        self.last_time = None
        self.callback = f'so101_fold_servo_{id(self)}'
        world.add_physics_callback(self.callback, self.sample_physics)

    @staticmethod
    def contact_config(stage, surface, ur5e_root):
        config = load_config()
        config['separate_horizontal_force'] = True
        jaw = 'gripper_link' if config['contact_jaw'] == 'fixed' else 'moving_jaw_so101_v1_link'
        return config, ContactTruth(stage, surface, jaw, ur5e_root=ur5e_root)

    def sample_physics(self, dt):
        now = float(self.world.current_time)
        if self.last_time is not None and now < self.last_time:
            self.servo.reset()
            self.monitor.reset(now)
            self.truth.initialize()
        if self.last_time is None or now >= self.last_time:
            self.monitor.sample(now, dt, self.truth)
        self.servo.step(now, dt)
        self.last_time = now

    def make_trace(self, contact=False):
        args = (self.scene, self.world, self.stage, self.status)
        options = dict(monitor=self.monitor, waypoint_dwell=.05, precise_dwell=.10, bias_gain=.12)
        if contact:
            return SO101ApproachContact(*args, **options)
        return SO101AdmittanceTrace(*args, **options, yield_to_ur5e=False, allow_both_jaws=True)

    def start(self, edge, ur5e_executor, route_path):
        self.edge = np.asarray(edge).copy()
        self.route_path = Path(route_path)
        self.retreat_used = False
        self.trace = self.make_trace(contact=True)
        self.trace.planner.obstacle = UR5eObstacle(
            ur5e_executor.robot, ur5e_executor.model, lambda: ur5e_executor._matrix(ur5e_executor.base_path),
            ur5e_executor.checked_geometry, tool_contact=True, refine_margin=FOLD_REFINEMENT_MARGIN)
        self.monitor.trace_planner = self.trace.planner
        self.status('UR5e fold complete and held; checking SO-101 approach and tabletop route')
        print(f'UR5e handoff joints (deg): {np.degrees(self.trace.planner.obstacle.joints).round(3).tolist()}', flush=True)
        self.submit('planning_post_fold', self.plan_after_fold)

    def submit(self, phase, plan, *data):
        trace = self.trace
        self.start_joints = trace.robot.get_joint_positions()[0].copy()
        self.pending = self.executor.submit(plan, trace.planner, *data,
                                            self.start_joints[trace.arm_indices],
                                            float(self.start_joints[trace.jaw_index]))
        self.monitor.phase = phase
        self.cancelled = False
        self.active = True

    def plan_after_fold(self, planner, arm, jaw):
        try:
            return self.plan_full_line(planner, arm, jaw)
        except ValueError as error:
            direct_error = str(error)
        planner.check(arm, jaw)
        obstacle = planner.obstacle
        edge = self.edge_from_ur5e(obstacle)
        for direction in (edge, edge[::-1]):
            try:
                planner.obstacle = None
                nominal = planner.plan(direction, arm, jaw, fixed_start=True)
            except ValueError:
                continue
            finally:
                planner.obstacle = obstacle
            joints, points, descent = nominal
            surface = SO101AdmittanceTrace.surface_start(planner.surface, points, descent)
            try:
                conflict = planner.first_approach_overlap(np.vstack((arm, joints[:surface + 1])), jaw, descent)
                backout = check_transfer_contact(planner, nominal, arm, jaw, conflict)
                self.plan_full_line(planner, backout, jaw)
                return nominal, conflict
            except ValueError:
                continue
        raise ValueError(f'No safe route for the full reference line: {direct_error}')

    def edge_from_ur5e(self, obstacle):
        edge = self.edge
        if np.linalg.norm(edge[1, :2] - obstacle.base[:2, 3]) < np.linalg.norm(edge[0, :2] - obstacle.base[:2, 3]):
            edge = edge[::-1]
        return edge

    def plan_full_line(self, planner, arm, jaw):
        edge = self.edge_from_ur5e(planner.obstacle)
        for direction in (edge, edge[::-1]):
            try:
                return planner.plan(direction, arm, jaw, fixed_start=True), None
            except ValueError as error:
                failure = str(error)
        raise ValueError(f'Both directions rejected: {failure}')

    def finish_plan(self):
        pending, self.pending = self.pending, None
        if self.cancelled:
            self.active = False
            return
        route, conflict = pending.result()
        trace = self.trace
        current = trace.robot.get_joint_positions()[0].copy()
        if np.max(abs(current - self.start_joints)) > .015:
            raise ValueError('SO-101 moved while planning')
        trace.planner.obstacle.update()
        if conflict is None:
            previous = trace
            self.trace = trace = self.make_trace()
            trace.planner = previous.planner
        trace.joints, trace.points, trace.descent_start = route
        trace.jaw = float(current[trace.jaw_index])
        if conflict is not None:
            self.retreat_used = True
            self.material_bindings = configure_robotiq_contact_material(self.stage, self.ur5e_root)
            trace.begin_contact_test(current, conflict)
        else:
            trace.planner.check_path(trace.jaw, (current[trace.arm_indices], trace.joints[0]))
            trace.save(self.route_path, current[trace.arm_indices], self.edge)
            self.monitor.phase = 'resumed_tabletop_trace'
            length = np.linalg.norm(self.edge[1, :2] - self.edge[0, :2]) * 1000.
            trace.begin(current, f'SO-101 tracing the full {length:.1f} mm inset line with 1 N tabletop admittance')

    def retreat_on_transfer_contact(self):
        trace = self.trace
        if self.retreat_used or not isinstance(trace, SO101AdmittanceTrace) or trace.index >= trace.descent_start:
            return
        if not self.monitor.truth_rows:
            return
        peak = self.monitor.truth_rows[-1]['ur5e_truth_peak_n']
        if not np.isfinite(peak) or peak < .12:
            return
        retreat = self.make_trace(contact=True)
        retreat.planner = trace.planner
        retreat.joints, retreat.points, retreat.descent_start = trace.joints, trace.points, trace.descent_start
        retreat.jaw = trace.jaw
        current = trace.robot.get_joint_positions()[0].copy()
        retreat.begin_transfer(current, self.start_joints[trace.arm_indices], trace.descent_start, index=trace.index + 1)
        self.trace = retreat
        self.retreat_used = True

    def tick(self):
        try:
            if self.pending is not None:
                if self.pending.done():
                    self.finish_plan()
                return
            if self.trace.active:
                self.retreat_on_transfer_contact()
                self.trace.tick()
            if not self.trace.active:
                if self.trace.result == APPROACH_CONTACT_COMPLETE:
                    self.trace.planner.obstacle.update()
                    self.status('SO-101 released UR5e contact; replanning to the same inset line')
                    self.submit('replanning_after_contact', self.plan_full_line)
                else:
                    self.active = False
                    self.restore_materials()
        except (ValueError, RuntimeError, OSError) as error:
            self.stop(f'SO-101 handoff stopped: {error}')

    def restore_materials(self):
        for binding, previous in self.material_bindings:
            if previous:
                binding.SetTargets(previous)
            else:
                binding.ClearTargets(removeSpec=True)
        self.material_bindings.clear()

    def stop(self, reason):
        if self.pending is not None:
            self.cancelled = True
            self.pending.cancel()
        self.active = self.pending is not None
        if self.trace is not None and self.trace.active:
            self.trace.stop(reason)
        else:
            self.status(reason)
        self.restore_materials()

    def close(self):
        self.restore_materials()
        self.executor.shutdown(wait=False, cancel_futures=True)
        if self.world.physics_callback_exists(self.callback):
            self.world.remove_physics_callback(self.callback)
        self.monitor.close()
