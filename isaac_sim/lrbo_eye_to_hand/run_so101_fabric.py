"""Single-arm Isaac scene for RGB-D fabric detection and SO-101 tracing."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback

import cv2
import numpy as np

from edge_tip_path import ARM_JOINTS, URDFModel
from fabric_overlay import draw_vectors, project_world
from fabric_short_edge import inward_offset_segment, short_edge_targets
from motion_recording import MotionRecording
from run_fabric_slide import FABRIC_CLOTH_SIZE, SO101_PARK_RAD, cloth_pose, configure_fabric_scene
from run_lrbo_isaac import WORKSPACE_ROOT, _load_scene_module
from so101_trace import MOUNT, UR5eObstacle, sample_line
from so101_admittance import (APPROACH_CONTACT_COMPLETE, SO101AdmittanceTrace, SO101ApproachContact,
                             check_transfer_contact, configure_robotiq_contact_material, plan_recovery)
from so101_monitor_ui import draw_force_overlay
from so101_video_overlay import CONTACT_FRAME_SIZE, FRAME_SIZE, draw_recording_dashboard
from workspace_surface import create_cloth_proxy, pixels_on_surface


APPROACH_PREVIEW_READY = "SO-101 approach overlap verified; both arms held"
APPROACH_HOLD_DEG = (-23.683, -75.705, 122.058, -149.198, -128.598, 1.728)


class FabricTrace:
    def __init__(self, scene, world, stage, camera, workdir, headless, monitor, ur5e=None, ur5e_root=None):
        self.scene, self.world, self.stage, self.camera = scene, world, stage, camera
        self.folder = Path(workdir)
        self.headless = headless
        self.monitor = monitor
        self.ur5e = ur5e
        self.ur5e_root = ur5e_root
        self.tool_contact = ur5e is not None and os.environ.get("SO101_TOOL_CONTACT") == "1"
        self.approach_preview = ur5e is not None and os.environ.get("SO101_APPROACH_PREVIEW") == "1"
        self.approach_record = self.approach_preview and os.environ.get("SO101_APPROACH_RECORD") == "1"
        self.random_ur5e = self.approach_record and os.environ.get('SO101_RANDOM_UR5E') == '1'
        self.approach_report = None
        self.approach_camera = None
        self.recovery_planning = False
        self.approach_edge = None
        self.ur5e_model = URDFModel(scene.SOURCE_URDF) if ur5e is not None else None
        self.ur5e_geometry = self.ur5e_model.collision_vertices() if self.ur5e_model else None
        self.worker = None
        self.worker_log = None
        self.edges = []
        self.trace = None
        self.planning = None
        self.cancel_plan = False
        self.planner_thread = ThreadPoolExecutor(max_workers=1)
        self.recording = None
        self.high_res_review = os.environ.get('FABRIC_HIGH_RES_REVIEW') == '1'
        self.preview_pixels = None
        self.next_preview = 0.
        self.request = 'detect' if os.environ.get('FABRIC_AUTOPREVIEW') == '1' else None
        if not headless:
            ui = scene.ui
            self.controls = ui.Window('SO-101 fabric tracing', width=530, height=130)
            with self.controls.frame:
                with ui.VStack(spacing=8):
                    with ui.HStack(height=34):
                        ui.Button('Detect fabric', clicked_fn=lambda: self.enqueue('detect'))
                        button = ('Run approach test' if self.approach_record else 'Check approach') if self.approach_preview else 'Trace reference line'
                        ui.Button(button, clicked_fn=lambda: self.enqueue('trace'))
                        ui.Button('STOP', clicked_fn=lambda: self.enqueue('stop'))
                    self.label = ui.Label('Detect fabric to preview the reference line.', word_wrap=True)
            self.image = ui.Window('D435 Live RGB', width=660, height=520)
            self.provider = ui.ByteImageProvider()
            with self.image.frame:
                ui.ImageWithProvider(self.provider)
            self.update_preview()

    def update_preview(self):
        if self.headless or not self.image.visible:
            return
        now = time.monotonic()
        if now < self.next_preview:
            return
        self.next_preview = now + .1
        frame = np.asarray(self.camera.get_current_frame().get('rgb'))
        if frame.shape not in ((480, 640, 3), (480, 640, 4)):
            return
        rgb = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
        if self.approach_report is not None:
            rgb = self.draw_approach_preview(rgb)
        elif self.preview_pixels is not None:
            rgb, _ = draw_vectors(rgb, self.geometry)
            cv2.polylines(rgb, [self.preview_pixels], False, (0, 255, 255), 3, cv2.LINE_AA)
        rgba = cv2.cvtColor(self.force_overlay(rgb, self.world.current_time), cv2.COLOR_RGB2RGBA)
        self.provider.set_bytes_data(bytearray(rgba), [640, 480])

    def force_overlay(self, rgb, now):
        return draw_force_overlay(rgb, self.monitor, now)

    def recording_overlay(self, rgb, now):
        return draw_recording_dashboard(rgb, self.monitor, now, tool_contact=self.tool_contact, combined_approach=self.approach_record)

    def status(self, message):
        print(f'[SO-101 fabric] {message}', flush=True)
        if not self.headless:
            self.label.text = message

    def enqueue(self, request):
        if request == 'stop' or (self.worker is None and self.planning is None
                                 and not (self.trace and self.trace.active)):
            self.request = request

    def detect(self):
        self.edges = []
        self.preview_pixels = None
        self.stage.RemovePrim('/SO101ReferenceLine')
        self.stage.RemovePrim('/SO101ApproachPreview')
        self.approach_report = None
        frame = self.camera.get_current_frame()
        rgb = np.asarray(frame.get('rgb'))
        depth = np.asarray(frame.get('distance_to_image_plane'), dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[:2] != (480, 640) or depth.shape != (480, 640):
            raise ValueError('D435 RGB-D is not ready. Try Detect fabric again.')
        self.rgb = rgb[..., :3].astype(np.uint8).copy()
        self.intrinsics = self.camera.get_intrinsics_matrix().copy()
        position, orientation = self.camera.get_world_pose(camera_axes='ros')
        self.world_camera = self.scene._matrix_from_rt(
            self.scene.quaternion_wxyz_to_matrix(orientation), position)
        np.savez_compressed(self.folder / 'frame.npz', rgb=self.rgb, depth=depth)
        diagnostic = os.environ.get('FABRIC_FRAME_DIAGNOSTICS')
        if diagnostic:
            np.savez_compressed(diagnostic, rgb=self.rgb, depth=depth)
        project = Path(os.environ.get('FABRIC_PROJECT', '/home/n/fabric_perception'))
        python = os.environ.get('FABRIC_PYTHON', str(project / 'experiments/nnunet_v2_AB/venv/bin/python'))
        env = os.environ.copy()
        for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONEXE', 'LD_LIBRARY_PATH', 'LD_PRELOAD'):
            env.pop(key, None)
        self.worker_log = (self.folder / 'worker.log').open('w+')
        try:
            self.worker = subprocess.Popen(
                [python, str(Path(__file__).with_name('fabric_worker.py')), '--project', str(project),
                 '--device', os.environ.get('FABRIC_DEVICE', 'cuda'), '--input', str(self.folder / 'frame.npz'),
                 '--output', str(self.folder / 'geometry.json')],
                env=env, stdout=self.worker_log, stderr=subprocess.STDOUT)
        except OSError:
            self.worker_log.close()
            self.worker_log = None
            raise
        self.worker_started = time.monotonic()
        self.status('Detecting fabric in the D435 RGB-D frame')

    def finish_detection(self):
        if self.worker.returncode:
            self.worker_log.seek(0)
            raise ValueError(self.worker_log.read()[-1800:])
        self.geometry = json.loads((self.folder / 'geometry.json').read_text())
        surface = self.scene.fabric_surface
        project = lambda pixels: pixels_on_surface(pixels, self.intrinsics, self.world_camera, surface)
        mount = self.scene.get_prim_world_matrix(self.stage, MOUNT)
        candidates = short_edge_targets(self.geometry, self.intrinsics, self.world_camera,
                                        surface.nominal_z, mount[:2, 3], projector=project)
        center = project(self.geometry['corner']).mean(axis=0)
        used = set()
        for candidate in candidates:
            if candidate['edge_index'] in used:
                continue
            used.add(candidate['edge_index'])
            edge = candidate['world_edge']
            self.edges.append(inward_offset_segment(edge, center - edge.mean(axis=0)))
        self.show_reference(self.edges[0])
        self.status('Detected four corners. Reference line is 30 mm inside the short edge.')
        if self.ur5e is not None and not self.random_ur5e and hold_ur5e(self.scene, self.ur5e):
            for _ in range(24):
                self.world.step(render=True)
        if self.headless and (self.approach_preview or os.environ.get('FABRIC_TEST_EXECUTE') == '1'):
            self.request = 'trace'

    def show_reference(self, edge):
        from pxr import Gf, UsdGeom
        points = sample_line(edge, self.scene.fabric_surface)
        display = points + [0., 0., .002]
        curve = UsdGeom.BasisCurves.Define(self.stage, '/SO101ReferenceLine')
        curve.CreateTypeAttr('linear')
        curve.CreatePointsAttr().Set([Gf.Vec3f(*p) for p in display])
        curve.CreateCurveVertexCountsAttr().Set([len(points)])
        curve.CreateWidthsAttr().Set([.003])
        curve.SetWidthsInterpolation('constant')
        curve.CreateDisplayColorAttr().Set([Gf.Vec3f(.1, .9, 1.)])
        if not self.headless:
            self.preview_pixels = np.rint(project_world(
                points, self.world_camera, self.intrinsics)).astype(np.int32)

    def start_trace(self):
        if not self.edges:
            raise ValueError('Detect four fabric corners first')
        if self.random_ur5e:
            self.status('Sampling UR5e poses for a jaw contact and a clear route back to the line.')
        elif self.approach_preview:
            self.status('Checking the nominal approach with both arms held.')
        else:
            self.status('Planning SO-101 motion. The arm will start when the route is ready.')
        trace_type = SO101ApproachContact if self.approach_record else SO101AdmittanceTrace
        self.trace = trace_type(self.scene, self.world, self.stage, self.status, monitor=self.monitor,
                                waypoint_dwell=.05, precise_dwell=.10, bias_gain=.12)
        self.plan_start = self.trace.robot.get_joint_positions()[0].copy()
        arm = self.plan_start[self.trace.arm_indices]
        jaw = float(self.plan_start[self.trace.jaw_index])
        self.cancel_plan = False
        self.trace.planner.obstacle = self.held_obstacle() if self.ur5e is not None else None
        plan = self.plan_approach_conflict if self.approach_preview else self.plan_edges
        if self.random_ur5e:
            plan = self.plan_random_approach
        self.planning = self.planner_thread.submit(plan, self.trace.planner, tuple(self.edges), arm, jaw)

    def held_obstacle(self):
        return UR5eObstacle(self.ur5e, self.ur5e_model,
                            lambda: self.scene.get_prim_world_matrix(self.stage, self.ur5e_root),
                            self.ur5e_geometry, tool_contact=self.tool_contact or self.approach_preview)

    @staticmethod
    def nominal_approach(planner, edges, arm, jaw):
        obstacle = planner.obstacle
        try:
            planner.obstacle = None
            return FabricTrace.plan_edges(planner, edges, arm, jaw)
        finally:
            planner.obstacle = obstacle

    @staticmethod
    def approach_conflict(planner, route, arm, jaw):
        joints, points, descent_start = route
        surface_start = SO101AdmittanceTrace.surface_start(planner.surface, points, descent_start)
        planner.check(arm, jaw)
        _, surface_margin = planner.clearance(joints[surface_start], jaw)
        conflict = planner.first_approach_overlap(np.vstack((arm, joints[:surface_start + 1])), jaw, descent_start)
        return dict(conflict, surface_start=surface_start, surface_start_clearance_m=surface_margin)

    @staticmethod
    def plan_approach_conflict(planner, edges, arm, jaw):
        edge, route = FabricTrace.nominal_approach(planner, edges, arm, jaw)
        return edge, route, FabricTrace.approach_conflict(planner, route, arm, jaw)

    @staticmethod
    def check_random_approach(planner, route, arm, jaw):
        obstacle = planner.obstacle
        arm_cloud = np.concatenate([cloud for (name, _), cloud in zip(obstacle.bounds_vertices, obstacle.clouds)
                                    if name != 'base_link_inertia'])
        height = planner.surface.height_xy(arm_cloud[:, :2])
        if np.any(arm_cloud[:, 2] < height + .005):
            raise ValueError('UR5e pose is too close to the table')
        conflict = FabricTrace.approach_conflict(planner, route, arm, jaw)
        joints, points, descent_start = route
        backout = check_transfer_contact(planner, route, arm, jaw, conflict)
        recovery, _ = plan_recovery(planner, joints, points, descent_start, backout, jaw)
        surface_start = SO101AdmittanceTrace.surface_start(planner.surface, recovery[1], recovery[2])
        conflict['prechecked_tabletop_distance_m'] = float(np.linalg.norm(recovery[1][-1, :2] - recovery[1][surface_start, :2]))
        return conflict

    @staticmethod
    def plan_random_approach(planner, edges, arm, jaw):
        edge, route = FabricTrace.nominal_approach(planner, edges, arm, jaw)
        obstacle = planner.obstacle
        seed_text = os.environ.get('SO101_UR5E_RANDOM_SEED')
        seed = int(seed_text) if seed_text is not None else int(np.random.SeedSequence().generate_state(1)[0])
        rng = np.random.default_rng(seed)
        indices = [obstacle.robot.dof_names.index(name) for name in ARM_JOINTS]
        names = {joint.get('name'): joint for joint in obstacle.model.joints.values()}
        limits = [names[name].find('limit') for name in ARM_JOINTS]
        lower, upper = ([float(limit.get(side)) for limit in limits] for side in ('lower', 'upper'))
        spans_deg = np.array([[4., 4., 5., 6., 8., 12.], [2., 2., 2.5, 3., 4., 10.],
                              [.7, .7, .9, 1., 1.4, 7.]])
        last_error = 'No pose within UR5e joint limits'
        try:
            for attempt in range(1, 129):
                span = spans_deg[(attempt - 1) % len(spans_deg)]
                angles_deg = APPROACH_HOLD_DEG + rng.uniform(-span, span)
                angles = np.radians(angles_deg)
                if np.any((angles < lower) | (angles > upper)):
                    continue
                joints = obstacle.joints.copy()
                joints[indices] = angles
                obstacle.bounds = obstacle.world_bounds(joints, obstacle.base)
                try:
                    conflict = FabricTrace.check_random_approach(planner, route, arm, jaw)
                except ValueError as error:
                    last_error = str(error)
                    continue
                conflict['ur5e_random'] = dict(seed=seed, attempt=attempt, joint_angles_deg=angles_deg.tolist())
                return edge, route, conflict
        finally:
            obstacle.bounds = obstacle.world_bounds(obstacle.joints, obstacle.base)
        raise ValueError(f'No valid UR5e contact pose in 128 samples (seed {seed}): {last_error}')

    @staticmethod
    def plan_edges(planner, edges, arm, jaw):
        obstacle = planner.obstacle
        error = None
        try:
            start = planner.point(arm)
            for edge in edges:
                candidates = (edge,)
                if obstacle is not None:
                    if np.linalg.norm(edge[1] - start) < np.linalg.norm(edge[0] - start):
                        edge = edge[::-1]
                    candidates = (edge, edge[::-1])
                for candidate in candidates:
                    planner.obstacle = None
                    try:
                        route = planner.plan(candidate, arm, jaw, fixed_start=obstacle is not None)
                        if obstacle is not None:
                            joints, points, descent_start = route
                            surface_start = SO101AdmittanceTrace.surface_start(planner.surface, points, descent_start)
                            planner.obstacle = obstacle
                            planner.check_path(jaw, np.vstack((arm, joints[:surface_start + 1])))
                        return candidate, route
                    except ValueError as rejected:
                        error = rejected
        finally:
            planner.obstacle = obstacle
        raise ValueError(f'Neither inset short edge has a clear SO-101 approach: {error}')

    def finish_plan(self):
        pending, self.planning = self.planning, None
        if self.cancel_plan:
            return
        if self.recovery_planning:
            self.finish_recovery(pending)
            return
        edge, route, *extra = pending.result()
        trace = self.trace
        current = trace.robot.get_joint_positions()[0].copy()
        if np.max(abs(current - self.plan_start)) > .015:
            raise ValueError('SO-101 moved during planning. Press Trace reference line again.')
        if self.random_ur5e:
            random_pose = extra[0]['ur5e_random']
            angles = random_pose['joint_angles_deg']
            self.status(f"Holding UR5e at sampled pose {random_pose['attempt']} from seed {random_pose['seed']}")
            hold_ur5e(self.scene, self.ur5e, angles_deg=angles, set_default=False)
            for _ in range(24):
                self.world.step(render=True)
            trace.planner.obstacle = self.held_obstacle()
            held = trace.planner.obstacle.joints[[self.ur5e.dof_names.index(name) for name in ARM_JOINTS]]
            if np.max(abs(held - np.radians(angles))) > .005:
                raise ValueError('UR5e did not settle at the sampled contact pose')
            current = trace.robot.get_joint_positions()[0].copy()
            if np.max(abs(current - self.plan_start)) > .015:
                raise ValueError('SO-101 moved while the UR5e hold was set')
            actual = self.approach_conflict(trace.planner, route, current[trace.arm_indices], current[trace.jaw_index])
            if any(actual[key] != extra[0][key] for key in ('phase', 'so101_link', 'ur5e_link')):
                raise ValueError('The held UR5e pose changed the checked approach contact')
            extra[0].update(actual)
        if trace.planner.obstacle is not None:
            trace.planner.obstacle.update()
        trace.joints, trace.points, trace.descent_start = route
        trace.jaw = float(current[trace.jaw_index])
        if self.approach_preview:
            self.save_approach_preview(trace, edge, extra[0])
            if self.approach_record:
                self.approach_edge = edge.copy()
                current = trace.robot.get_joint_positions()[0].copy()
                self.start_recording(trace)
                trace.begin_contact_test(current, extra[0])
            return
        trace.planner.check_path(trace.jaw, (current[trace.arm_indices], trace.joints[0]))
        suffix = "ur5e" if self.ur5e is not None else "single"
        trace.save(WORKSPACE_ROOT / f'isaac_sim/recordings/so101_{suffix}_route.json',
                   current[trace.arm_indices], edge)
        self.show_reference(edge)
        self.start_recording(trace)
        trace.begin(current, 'SO-101 tracing the inset edge with 1 N motor-estimated Fz')

    def start_recovery(self):
        approach = self.trace
        current = approach.robot.get_joint_positions()[0].copy()
        self.plan_start = current
        self.monitor.phase = 'replanning_after_contact'
        self.recovery_planning = True
        self.cancel_plan = False
        self.status('SO-101 clear of UR5e; planning an entry onto the same reference line')
        planner = approach.planner
        planner.obstacle.update()
        self.planning = self.planner_thread.submit(
            plan_recovery, planner, approach.joints, approach.points, approach.descent_start,
            current[approach.arm_indices], float(current[approach.jaw_index])
        )

    def finish_recovery(self, pending):
        self.recovery_planning = False
        approach = self.trace
        current = approach.robot.get_joint_positions()[0].copy()
        try:
            route, skipped = pending.result()
            if np.max(abs(current - self.plan_start)) > .015:
                raise ValueError('SO-101 moved during recovery planning')
            approach.planner.obstacle.update()
            trace = SO101AdmittanceTrace(self.scene, self.world, self.stage, self.status,
                                         monitor=self.monitor, yield_to_ur5e=False,
                                         waypoint_dwell=.05, precise_dwell=.10, bias_gain=.12)
            trace.planner = approach.planner
            trace.joints, trace.points, trace.descent_start = route
            trace.jaw = float(current[trace.jaw_index])
            trace.planner.check_path(trace.jaw, (current[trace.arm_indices], trace.joints[0]))
            folder = Path(os.environ['FABRIC_RECORDING_DIR'])
            trace.save(folder / 'resumed_route.json', current[trace.arm_indices], self.approach_edge)
            self.monitor.phase = 'resumed_tabletop_trace'
            self.monitor.trace_planner = trace.planner
            self.trace = trace
            trace.begin(current, f'SO-101 taking the checked detour to the same line, {skipped * 1000:.1f} mm past the obstructed start')
        except (ValueError, RuntimeError) as error:
            self.trace.stop(str(error))

    def start_recording(self, trace):
        if self.recording is None:
            self.recording = self.make_recording()
        self.monitor.trace_planner = trace.planner
        self.recording.start(self.world.current_time)

    def make_recording(self):
        if self.high_res_review:
            # View from the SO-101 side so the held UR5e does not hide the trace.
            view = ([1.20, .38, .85], [.67, -.17, .065]) if self.approach_record else None
            return MotionRecording.high_resolution_review(self.camera, self.stage, WORKSPACE_ROOT, self.scene, view=view)
        size = CONTACT_FRAME_SIZE if self.tool_contact else FRAME_SIZE
        return MotionRecording(self.camera, self.stage, WORKSPACE_ROOT, wide_view=True, frame_size=size)

    def save_approach_preview(self, trace, edge, conflict):
        from pxr import Gf, UsdGeom

        start = trace.planner.point(self.plan_start[trace.arm_indices])
        points = np.vstack((start, trace.points[:conflict['surface_start'] + 1]))
        self.stage.RemovePrim('/SO101ApproachPreview')
        preview_path = '/SO101ApproachPreview'
        curve = UsdGeom.BasisCurves.Define(self.stage, preview_path + '/TipApproach')
        curve.CreateTypeAttr('linear')
        curve.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in points])
        curve.CreateCurveVertexCountsAttr().Set([len(points)])
        curve.CreateWidthsAttr().Set([.003])
        curve.SetWidthsInterpolation('constant')
        curve.CreateDisplayColorAttr().Set([Gf.Vec3f(.1, .58, 1.)])
        marker = UsdGeom.Sphere.Define(self.stage, preview_path + '/PredictedOverlap')
        marker.CreateRadiusAttr(.007)
        marker.AddTranslateOp().Set(Gf.Vec3d(*conflict['overlap_world_m']))
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(1., .1, .1)])
        self.show_reference(edge)
        self.approach_report = dict(conflict, tip_approach_world_m=points.tolist(),
                                    reference_edge_world_m=np.asarray(edge).tolist(),
                                    so101_park_rad=self.plan_start[trace.arm_indices].tolist(),
                                    ur5e_hold_rad=trace.planner.obstacle.joints.tolist(),
                                    ur5e_joint_names=list(self.ur5e.dof_names),
                                    nominal_joints_rad=trace.joints[:conflict['surface_start'] + 1].tolist(),
                                    executable=False)
        folder = Path(os.environ['FABRIC_RECORDING_DIR'])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'approach_preview.json').write_text(json.dumps(self.approach_report, indent=2) + '\n')
        if self.approach_camera is None:
            recorder = self.make_recording()
            self.approach_camera = recorder.camera
            if self.approach_record:
                self.recording = recorder
        camera = self.approach_camera
        camera.resume()
        try:
            for _ in range(12):
                self.world.step(render=True)
            frame = np.asarray(camera.get_rgba())
            width, height = camera.get_resolution()
            if frame.shape != (height, width, 4):
                raise ValueError('Wide-view camera image unavailable for the approach preview')
            position, orientation = camera.get_world_pose(camera_axes='ros')
            world_camera = self.scene._matrix_from_rt(self.scene.quaternion_wxyz_to_matrix(orientation), position)
            intrinsics = np.diag([640 / width, 480 / height, 1.]) @ camera.get_intrinsics_matrix()
            rgb = cv2.resize(np.asarray(frame[..., :3], dtype=np.uint8), (640, 480), interpolation=cv2.INTER_AREA)
            rgb = self.draw_approach_preview(rgb, world_camera=world_camera, intrinsics=intrinsics)
        finally:
            camera.pause()
        trace.planner.obstacle.update()
        if not cv2.imwrite(str(folder / 'approach_preview.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError('Could not save the approach preview image')
        trace.result = APPROACH_PREVIEW_READY
        self.status(f"{trace.result}: {conflict['phase']} waypoint {conflict['waypoint']}, "
                    f"{conflict['so101_link']} vs {conflict['ur5e_link']}")

    def draw_approach_preview(self, rgb, *, world_camera=None, intrinsics=None):
        if world_camera is None:
            world_camera, intrinsics = self.world_camera, self.intrinsics
        report = self.approach_report
        rgb = rgb.copy()
        project = lambda points: np.rint(project_world(points, world_camera, intrinsics)).astype(np.int32)
        cv2.polylines(rgb, [project(report['tip_approach_world_m'])], False, (35, 150, 255), 3, cv2.LINE_AA)
        cv2.polylines(rgb, [project(report['reference_edge_world_m'])], False, (20, 235, 230), 2, cv2.LINE_AA)
        location, = project([report['overlap_world_m']])
        cv2.drawMarker(rgb, tuple(location), (255, 60, 60), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
        cv2.rectangle(rgb, (0, 0), (639, 56), (20, 29, 40), -1)
        cv2.putText(rgb, 'Blue approach | Cyan tabletop reference | Red predicted overlap', (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, .49, (240, 245, 245), 1, cv2.LINE_AA)
        message = f"{report['phase'].title()} waypoint {report['waypoint']} | both arms held"
        cv2.putText(rgb, message, (8, 43), cv2.FONT_HERSHEY_SIMPLEX, .50, (240, 245, 245), 1, cv2.LINE_AA)
        return rgb

    def tick(self):
        if self.worker is not None:
            if time.monotonic() - self.worker_started > 300:
                self.worker.kill()
            if self.worker.poll() is not None:
                try:
                    self.finish_detection()
                finally:
                    self.worker = None
                    self.worker_log.close()
                    self.worker_log = None
        request, self.request = self.request, None
        if request == 'stop':
            if self.planning is not None:
                self.cancel_plan = True
                self.planning.cancel()
                if self.recovery_planning:
                    self.recovery_planning = False
                    self.trace.stop('SO-101 recovery planning cancelled')
                else:
                    self.status('SO-101 planning cancelled')
            elif self.trace and self.trace.active:
                self.trace.stop('SO-101 stopped by user')
        elif request == 'detect':
            self.detect()
        elif request == 'trace':
            self.start_trace()
        if self.planning is not None and self.planning.done():
            self.finish_plan()
        if self.trace and self.trace.active:
            self.trace.tick()
        if (self.approach_record and self.trace and not self.trace.active and self.planning is None
                and self.trace.result == APPROACH_CONTACT_COMPLETE):
            self.start_recovery()
        if self.recording and self.recording.writer is not None:
            overlay = None if self.high_res_review else self.recording_overlay
            self.recording.tick(self.world.current_time, overlay=overlay)
            if not self.trace.active and self.planning is None:
                self.recording.stop(self.world.current_time, self.trace.result)
                self.monitor.force_control.clear()

    def close(self):
        self.planner_thread.shutdown(wait=False, cancel_futures=True)
        if self.worker is not None:
            self.worker.kill()
            self.worker.wait()
        if self.worker_log is not None:
            self.worker_log.close()
        if self.recording and self.recording.writer is not None:
            self.recording.stop(self.world.current_time, 'Application closed')


def hold_ur5e(scene, robot, *, angles_deg=None, set_default=True):
    if angles_deg is None:
        preset = os.environ.get('SO101_UR5E_JOINTS_DEG')
        if preset is not None:
            angles_deg = [float(value) for value in preset.split(',')]
        elif os.environ.get('SO101_APPROACH_PREVIEW') == '1':
            angles_deg = APPROACH_HOLD_DEG
        elif os.environ.get('SO101_TOOL_CONTACT') == '1':
            angles_deg = (-39.88, -93.023, 136.396, -133.364, -90.008, 6.162)
        else:
            return False
    angles = np.radians(angles_deg)
    if angles.shape != (len(ARM_JOINTS),) or not np.all(np.isfinite(angles)):
        raise ValueError('SO101_UR5E_JOINTS_DEG needs six finite joint angles in native order')
    model = URDFModel(scene.SOURCE_URDF)
    joints = {joint.get('name'): joint for joint in model.joints.values()}
    for name, angle in zip(ARM_JOINTS, angles):
        limits = joints[name].find('limit')
        if not float(limits.get('lower')) <= angle <= float(limits.get('upper')):
            raise ValueError(f'UR5e hold angle out of bounds: {name}')
    positions = np.asarray(robot.get_joint_positions()).copy()
    arm = [robot.dof_names.index(name) for name in ARM_JOINTS]
    positions[arm] = angles
    controller = robot.get_articulation_controller()
    kp, kd = (np.asarray(gain).reshape(-1).copy() for gain in controller.get_gains())
    kp[arm], kd[arm] = 100000., 2000.
    controller.set_gains(kps=kp, kds=kd, save_to_usd=False)
    zero = np.zeros_like(positions)
    if set_default:
        robot.set_joints_default_state(positions=positions, velocities=zero)
    robot.set_joint_positions(positions)
    robot.set_joint_velocities(zero)
    robot.get_articulation_controller().apply_action(scene.ArticulationAction(joint_positions=positions))
    print(f'UR5e held at custom joint angles (deg): {np.degrees(angles).round(3).tolist()}', flush=True)
    return True


def main():
    headless = os.environ.get('ISAAC_HEADLESS') == '1'
    os.environ['FABRIC_DEFORMABLE'] = '0'
    with_ur5e = os.environ.get('SO101_WITH_UR5E') == '1'
    tool_contact = with_ur5e and os.environ.get('SO101_TOOL_CONTACT') == '1'
    recording_folder = 'so101_ur5e_contact_motion' if tool_contact else ('so101_ur5e_motion' if with_ur5e else 'so101_motion')
    if os.environ.get('SO101_APPROACH_PREVIEW') == '1':
        recording_folder = ('so101_ur5e_approach_contact_motion' if os.environ.get('SO101_APPROACH_RECORD') == '1'
                            else 'so101_ur5e_approach_preview')
        if os.environ.get('SO101_RANDOM_UR5E') == '1':
            recording_folder = 'so101_ur5e_random_contact_motion'
    os.environ.setdefault('FABRIC_RECORDING_DIR', str(WORKSPACE_ROOT / 'isaac_sim/recordings' / recording_folder))
    scene = _load_scene_module()
    app = scene.simulation_app
    try:
        import omni.usd
        from pxr import UsdGeom, UsdLux
        from so101_monitor import ContactTruth, MotorMonitor
        from so101_monitor_ui import MonitorPanel
        from so101_motor import IsaacServoAdapter, load_config

        with TemporaryDirectory(prefix='isaac-so101-single-') as folder:
            configure_fabric_scene(scene, folder, physics_hz=480)
            ur5e = ur5e_root = None
            if with_ur5e:
                stage = scene.open_robot_stage(scene.import_ur5e())
                ur5e_root = scene.find_robot_root(stage)
                scene.set_ur5e_base_pose(stage, ur5e_root)
            else:
                omni.usd.get_context().new_stage()
                stage = omni.usd.get_context().get_stage()
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            world = scene.World(stage_units_in_meters=1.)
            if with_ur5e:
                root = scene.ensure_ur5e_articulation_root(stage, ur5e_root)
                ur5e = scene.create_ur5e_articulation(root, world)
            scene.create_ground(world, stage)
            scene.create_workspace(world, stage)
            UsdLux.DomeLight.Define(stage, '/FabricLight').CreateIntensityAttr(1000.)
            xy, yaw = cloth_pose(scene, FABRIC_CLOTH_SIZE)
            create_cloth_proxy(world, stage, scene, xy, yaw, FABRIC_CLOTH_SIZE, scene.fabric_surface)
            camera = scene.create_d435()
            if not headless:
                scene.configure_main_view()
            config = load_config()
            config['separate_horizontal_force'] = True
            contact_link = ('gripper_link' if config['contact_jaw'] == 'fixed'
                            else 'moving_jaw_so101_v1_link')
            if tool_contact:
                configure_robotiq_contact_material(stage, ur5e_root)
            truth = ContactTruth(stage, scene.fabric_surface, contact_link, ur5e_root=ur5e_root if tool_contact else None)
            world.reset()
            if ur5e is not None:
                scene.finalize_ur5e_articulation(ur5e)
            truth.initialize()
            robot = scene.so101
            park = np.array([[SO101_PARK_RAD[name] for name in robot.dof_names]])
            zero = np.zeros_like(park)
            robot.set_joints_default_state(positions=park, velocities=zero)
            robot.set_joint_positions(park)
            robot.set_joint_velocities(zero)
            scene.so101 = servo = IsaacServoAdapter(robot, config)
            servo.set_joint_position_targets(park)
            base = scene.get_prim_world_matrix(stage, MOUNT)
            surface = scene.fabric_surface
            monitor = MotorMonitor(
                servo, config, base, WORKSPACE_ROOT / 'isaac_sim/recordings/so101_telemetry',
                {'physics_backend': 'CPU PhysX', 'physics_dt_s': world.get_physics_dt(),
                 'rendering_dt_s': world.get_rendering_dt(), 'surface_seed': int(surface.source.seed),
                 'surface_seam_scale': surface.seam_scale, 'cloth_xy_m': xy.tolist(), 'cloth_yaw_rad': float(yaw)})
            previous_time = None
            callback_name = 'so101_servo_and_observations'

            def physics_step(dt):
                nonlocal previous_time
                now = float(world.current_time)
                if previous_time is not None and now < previous_time:
                    servo.reset()
                    monitor.reset(now)
                    truth.initialize()
                if previous_time is None or now >= previous_time:
                    monitor.sample(now, dt, truth)
                servo.step(now, dt)
                previous_time = now

            world.add_physics_callback(callback_name, physics_step)
            if os.environ.get('SO101_RECORD_TELEMETRY') == '1':
                monitor.start_recording()
            scene.aim_d435()
            camera.initialize()
            scene.configure_d435_clipping()
            camera.add_distance_to_image_plane_to_frame()
            for _ in range(90):
                world.step(render=True)
            print('SO-101 fabric scene ready' + (' with held UR5e' if with_ur5e else ''), flush=True)
            control = FabricTrace(scene, world, stage, camera, folder, headless, monitor, ur5e, ur5e_root)
            panel = None
            if not headless:
                def reset_simulation():
                    nonlocal previous_time
                    if control.worker is not None or control.planning is not None or (control.trace and control.trace.active):
                        control.status('Stop the operation before resetting simulation.')
                        return
                    world.remove_physics_callback(callback_name)
                    try:
                        world.reset()
                        servo.reset()
                        servo.set_joint_position_targets(park)
                        monitor.reset(float(world.current_time))
                        truth.initialize()
                        previous_time = None
                    finally:
                        world.add_physics_callback(callback_name, physics_step)
                    control.edges.clear()
                    control.preview_pixels = None
                    stage.RemovePrim('/SO101ReferenceLine')
                    stage.RemovePrim('/SO101ApproachPreview')
                    control.approach_report = None
                    control.status('Simulation reset. Detect fabric before tracing.')
                panel = MonitorPanel(scene.ui, monitor, reset_simulation=reset_simulation)
            try:
                if headless and os.environ.get('SO101_TEST_MOTOR_EXPERIMENTS') == '1':
                    from so101_motor_validation import run_experiments
                    monitor.start_recording()
                    run_experiments(scene, world, stage, servo, monitor,
                                    WORKSPACE_ROOT / 'isaac_sim/recordings/so101_single_route.json')
                while app.is_running():
                    world.step(render=True)
                    control.update_preview()
                    if panel is not None:
                        panel.update()
                    if not world.is_playing():
                        continue
                    try:
                        control.tick()
                    except (ValueError, OSError, RuntimeError) as error:
                        if control.trace and control.trace.active:
                            control.trace.stop(str(error))
                        control.status(str(error))
                        if headless:
                            raise
                    if headless and control.trace and control.planning is None and not control.trace.active:
                        if control.trace.result == APPROACH_PREVIEW_READY:
                            return
                        if tool_contact and not control.approach_record and control.trace.result == 'SO-101 inset trace complete':
                            raise RuntimeError('The test route completed without physical UR5e contact')
                        if control.trace.result not in ('SO-101 inset trace complete', 'SO-101 yielded to UR5e and stopped',
                                                        'SO-101 released physical UR5e contact and stopped'):
                            raise RuntimeError(control.trace.result or 'SO-101 trace did not complete')
                        return
                    if headless and control.edges and not control.approach_preview and os.environ.get('FABRIC_TEST_EXECUTE') != '1':
                        return
            finally:
                try:
                    control.close()
                finally:
                    world.remove_physics_callback(callback_name)
                    monitor.close()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
