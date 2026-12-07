"""RGB-D fabric_perception adapter for Isaac UR5e sliding grasp."""
import json
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import cv2
from run_paper_slide import PaperDetector, PaperExecutor, spawn_paper, host
from paper_slide import pixels_on_table, contact_at_target
from edge_tip_path import tool_orientation, unit
from fabric_target import select_target
from fabric_short_edge import short_edge_targets, inward_offset_segment, corner_tool_z_twist, offset_grasp_target
from fabric_models import discover_models
from fabric_overlay import draw_vectors, draw_path
from fabric_fold import append_axis_aimed_fold
from calibration_comparison import load_calibration


SO101_CLOTH_CENTER = (0.529, -0.0315317)
SO101_CLOTH_YAW_DEG = 140.2
SO101_SURFACE_SEED = 749128472
SO101_FOLD_MOUNT_OFFSET = (.48, -.25)
SO101_FOLD_PARK_PAN_RAD = -.55


class FabricDetector(PaperDetector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.worker = None
        self.worker_directory = None
        self.worker_log = None
        self.fabric_geometry = None
        self.folder_picker = None
        self.calibration_files = []
        self.models = []
        self.inference_model = None
        self.use_scene_pose = True
        self._autopreview_started = False
        self.motion_recording = None
        self.high_res_review = False
        self._cloth_reset_requested = False
        self.so101_trace = None
        self.so101_handoff = None
        self._so101_replay_requested = False

    def create_control_window(self):
        scene = host.lrbo.SCENE
        ui = scene.ui
        if getattr(scene, 'so101_contact_config', None) is not None:
            from so101_fold_handoff import SO101FoldHandoff

            self.so101_handoff = SO101FoldHandoff(
                scene, self.world, self.stage, self.robot_base_path, self._set_path_status,
                host.lrbo.WORKSPACE_ROOT / 'isaac_sim/recordings/so101_telemetry')
            if os.environ.get('ISAAC_HEADLESS') != '1':
                from so101_monitor_ui import MonitorPanel

                self.so101_monitor_panel = MonitorPanel(ui, self.so101_handoff.monitor)
        self._control_window = ui.Window("Fabric sliding grasp", width=650, height=550, position_x=20, position_y=100)
        with self._control_window.frame:
            with ui.VStack(spacing=8, height=0):
                with ui.HStack(height=25):
                    self.scene_pose_model = ui.SimpleBoolModel(True)
                    ui.CheckBox(self.scene_pose_model, width=24)
                    ui.Label("Use Isaac scene camera/base pose (simulation)")
                    self.scene_pose_model.add_value_changed_fn(self.change_coordinate_source)
                ui.Label("Saved hand-eye calibration folder (used when unchecked)", height=24)
                with ui.HStack(height=28, spacing=6):
                    self.folder_model = ui.StringField().model
                    default = os.environ.get("OPENCV_CALIBRATION_FILE", "")
                    self.folder_model.set_value(str(Path(default).parent if default else host.lrbo.WORKSPACE_ROOT / "isaac_sim/calibration"))
                    ui.Button("Browse folder", width=115, clicked_fn=self.browse_folder)
                    ui.Button("Load folder", width=100, clicked_fn=self.load_folder)
                self.files_frame = ui.Frame(height=28)
                with self.files_frame:
                    self.file_combo = ui.ComboBox(0, "No calibration loaded")
                self.calibration_status = ui.Label("", height=36, word_wrap=True)
                ui.Label("Vision model folder (RGB-D nnU-Net)", height=24)
                with ui.HStack(height=28, spacing=6):
                    self.model_folder = ui.StringField().model
                    project = Path(os.environ.get('FABRIC_PROJECT','/home/n/fabric_perception'))
                    self.model_folder.set_value(str(project/'experiments'))
                    ui.Button("Browse folder", width=115, clicked_fn=self.browse_model_folder)
                    ui.Button("Scan models", width=100, clicked_fn=self.scan_models)
                self.models_frame = ui.Frame(height=28)
                self.model_status = ui.Label("", height=28, word_wrap=True)
                with ui.HStack(height=38, spacing=8):
                    ui.Button("1. Enable vision", clicked_fn=self.request_detection)
                    ui.Button("2. Generate path", clicked_fn=self.request_preview)
                    execute_label = ("3. Fold → SO-101 trace" if getattr(host.lrbo.SCENE, 'so101', None)
                                     is not None else "3. Execute motion")
                    ui.Button(execute_label, clicked_fn=self.request_execution)
                self.force_status=ui.Label("Wrist force: idle | contact gate > 1 N | band 1-2 N | target 1.5 N",height=30,word_wrap=True)
                with ui.HStack(height=32,spacing=8):
                    self._cloth_reset_button=ui.Button("New cloth / Reset",clicked_fn=self.request_cloth_reset)
                    if getattr(host.lrbo.SCENE, 'so101', None) is not None:
                        ui.Button("Replay saved SO-101", clicked_fn=self.request_so101_replay)
                    ui.Button("STOP",clicked_fn=self.request_stop)
                self._path_status = ui.Label("Select saved calibration, then Enable vision.", height=70, word_wrap=True)
        self.load_folder()
        self.scan_models()
        return self._control_window

    def _show_image(self, title, rgba):
        if os.environ.get("ISAAC_HEADLESS") == "1": return
        super()._show_image(title, rgba)
        window = self._image_windows[title]
        window.position_x = 700
        window.position_y = 100

    def busy(self):
        return (self.worker is not None or (self.executor is not None and self.executor.active)
                or self._so101_replay_requested
                or (self.so101_handoff is not None and self.so101_handoff.active)
                or (self.so101_trace is not None and self.so101_trace.active))

    @property
    def so101_route_path(self):
        return host.lrbo.WORKSPACE_ROOT / 'isaac_sim/recordings/so101_route.json'

    def request_so101_replay(self):
        if self.busy() or self._execute_requested or self._preview_requested or self._cloth_reset_requested:
            self._set_path_status('Wait for the current operation before replaying SO-101')
            return
        self._so101_replay_requested = True

    def replay_so101(self):
        from edge_tip_path import URDFModel
        from so101_fold_handoff import FOLD_REFINEMENT_MARGIN
        from so101_trace import UR5eObstacle

        scene = host.lrbo.SCENE
        if not self.world.is_playing():
            raise ValueError('Resume simulation before replay')
        if not self.so101_route_path.is_file():
            raise ValueError('No saved SO-101 route is available')
        model = URDFModel(scene.SOURCE_URDF)
        obstacle = UR5eObstacle(self.robot, model,
                                lambda: scene.get_prim_world_matrix(self.stage, self.robot_base_path),
                                model.collision_vertices(), tool_contact=True, refine_margin=FOLD_REFINEMENT_MARGIN)
        self.so101_trace = self.so101_handoff.make_trace()
        self.so101_handoff.monitor.phase = 'resumed_tabletop_trace'
        self.so101_handoff.monitor.trace_planner = self.so101_trace.planner
        self.so101_trace.replay(self.so101_route_path, obstacle)

    def start_so101_after_fold(self):
        if self.so101_handoff is None or self.executor is None:
            return
        completed = getattr(self.executor, 'completed_plan', None)
        if completed is None:
            return
        self.executor.completed_plan = None
        if completed is not self.path_plan or 'fold_tcp' not in completed:
            return
        try:
            self.so101_handoff.start(completed['inset_edge_world'], self.executor, self.so101_route_path)
        except (ValueError, RuntimeError, OSError) as error:
            self._set_path_status(f'UR5e fold complete; SO-101 trace rejected: {error}')

    def browse_folder(self):
        from omni.kit.window.filepicker import FilePickerDialog
        if self.busy():
            self._set_path_status("Stop/wait before changing calibration")
            return
        def selected(filename, directory):
            path = Path(directory) / filename if filename else Path(directory)
            if path.is_file(): path = path.parent
            self.folder_model.set_value(str(path))
            self.folder_picker.hide()
            self.load_folder()
        self.folder_picker = FilePickerDialog("Select calibration folder", allow_multi_selection=False,
            apply_button_label="Select folder", click_apply_handler=selected,
            click_cancel_handler=lambda *_: self.folder_picker.hide())

    def load_folder(self):
        if self.busy():
            self._set_path_status("Stop/wait before changing calibration")
            return
        self._invalidate_path()
        folder = Path(self.folder_model.get_value_as_string()).expanduser()
        files = []
        for pattern in ("*.yaml", "*.yml", "*.json"):
            for path in folder.glob(pattern):
                try:
                    load_calibration(path)
                    files.append(path.resolve())
                except (ValueError, OSError, KeyError, TypeError):
                    continue
        self.calibration_files = sorted(files, key=lambda path:path.name, reverse=True)
        self.files_frame.clear()
        with self.files_frame:
            self.file_combo = host.lrbo.SCENE.ui.ComboBox(0, *([p.name for p in self.calibration_files] or ["No valid calibration files"]))
        self.calibration_status.text = f"{len(files)} saved calibration files. Select the existing file to use."

    def change_coordinate_source(self, model):
        if self.busy():
            model.set_value(self.use_scene_pose)
            self._set_path_status('Stop/wait before changing coordinate source')
            return
        self.use_scene_pose = model.as_bool
        self._invalidate_path()
        self._set_path_status('Coordinate source changed; generate path again')

    def load_selected_calibration(self):
        if self.use_scene_pose:
            scene = host.lrbo.SCENE
            world_base = scene.get_prim_world_matrix(self.stage, self.robot_base_path)
            p, q = self.camera.get_world_pose(camera_axes='ros')
            world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(q), p)
            matrix = np.linalg.inv(world_base) @ world_camera
            self.calibration_source = 'Isaac scene pose'
            return dict(matrix=matrix, ground_truth=matrix.copy(), path='isaac://current-scene',
                        metadata={'camera_resolution': f'{scene.CAMERA_RESOLUTION[0]} x {scene.CAMERA_RESOLUTION[1]}'})
        index = self.file_combo.model.get_item_value_model().as_int
        if not self.calibration_files or not 0 <= index < len(self.calibration_files):
            raise ValueError("Choose a folder containing saved calibration YAML/JSON")
        self.calibration_source = "Saved file"
        return load_calibration(self.calibration_files[index])

    def browse_model_folder(self):
        from omni.kit.window.filepicker import FilePickerDialog
        if self.busy():
            self._set_path_status('Wait/stop before changing models')
            return
        def selected(filename, directory):
            path = Path(directory)/filename if filename else Path(directory)
            if path.is_file(): path = path.parent
            self.model_folder.set_value(str(path))
            self.folder_picker.hide()
            self.scan_models()
        self.folder_picker = FilePickerDialog('Select vision model folder', allow_multi_selection=False,
            apply_button_label='Select folder', click_apply_handler=selected,
            click_cancel_handler=lambda *_: self.folder_picker.hide())

    def scan_models(self):
        if self.busy():
            self._set_path_status('Wait/stop before changing models')
            return
        self._invalidate_path()
        self.fabric_geometry = None
        self.models = discover_models(self.model_folder.get_value_as_string())
        default = os.environ.get('FABRIC_EXPERIMENT','custom_rgbd_eight_finetune_20261110')
        index = next((i for i, record in enumerate(self.models)
                      if Path(record['experiment']).name == default and record['checkpoint'].endswith('checkpoint_final.pth')), 0)
        self.models_frame.clear()
        with self.models_frame:
            self.model_combo = host.lrbo.SCENE.ui.ComboBox(index, *([r['label'] for r in self.models] or ['No compatible models']))
        self.model_combo.model.add_item_changed_fn(self.model_changed)
        self.model_status.text = f'{len(self.models)} RGB-D checkpoints. Switching requires new vision detection.'

    def selected_model(self):
        index = self.model_combo.model.get_item_value_model().as_int
        if not self.models or not 0 <= index < len(self.models):
            raise ValueError('Select a compatible RGB-D model first')
        return self.models[index]['checkpoint']

    def model_changed(self, *_):
        if self.busy():
            self._set_path_status('Selection applies to the next detection; current operation keeps its model')
            return
        self._invalidate_path()
        self.fabric_geometry = None
        self._set_path_status('Model changed. Enable vision again before generating a path.')

    def clear_detection(self):
        if self.worker is not None:
            self._set_path_status('Inference running; wait for completion before clearing')
            return
        super().clear_detection()
        self.fabric_geometry = None

    def request_cloth_reset(self):
        if self.busy() or self._execute_requested:
            self._set_path_status('Stop motion / wait for inference before resetting cloth')
            return
        if self.world is not None and not self.world.is_playing():
            self._set_path_status('Resume simulation before resetting cloth')
            return
        self._detect_requested=False;self._preview_requested=False
        self._cloth_reset_requested=True

    def _reset_cloth(self):
        self._cloth_reset_requested=False
        if self.busy() or self._execute_requested:
            self._set_path_status('Stop motion / wait for inference before resetting cloth')
            return
        if self.world is not None and not self.world.is_playing():
            self._set_path_status('Resume simulation before resetting cloth')
            return
        cloth=getattr(host.lrbo.SCENE,'fabric_cloth',None)
        if self.executor is not None:self.executor.close();self.executor=None
        self.clear_detection()
        self.inference_model=None;self.fabric_vectors=None
        for name in ('captured_depth','captured_cloth_points','captured_intrinsics','captured_camera_gt',
                     'captured_world_base','captured_cube_world'):
            if hasattr(self,name):delattr(self,name)
        self.camera_reads_suspended=False
        resume=getattr(self.camera,'resume',None)
        if resume is not None:resume()
        try:
            scene=host.lrbo.SCENE
            if cloth is None:
                spawn_fabric_proxy(self.world, self.stage, reset=True)
                self._set_path_status('Visual cloth reset. Enable vision and generate a new path.')
            else:
                from cloth_spawn import regenerate_cloth
                options = {}
                if getattr(scene, 'so101', None) is not None:
                    options['pose'] = cloth_pose(scene, np.asarray(cloth.shape.half_size) * 2, reset=True)
                scene.fabric_cloth = regenerate_cloth(self.world, self.stage, cloth, scene.WORKSPACE_CENTER,
                                                      [scene.TABLE_WIDTH, scene.TABLE_DEPTH], **options)
                self._set_path_status('Cloth reset. Wait for it to settle, then enable vision and generate a new path.')
        except Exception as error:
            if cloth is not None:
                cloth.last_error=str(error)
            self._set_path_status(f'Cloth reset failed: {error}')

    def request_detection(self):
        if self.busy():
            self._set_path_status('Motion/inference already running')
            return
        try:
            self.load_selected_calibration()
            self.inference_model = self.selected_model()
            self.fabric_geometry = None
            super().request_detection()
        except Exception as error:
            self._set_path_status(f'Vision rejected: {error}')

    def request_preview(self):
        if self.busy():
            self._set_path_status('Wait for vision/motion to finish')
            return
        if self.fabric_geometry is None or self.selected_model() != self.inference_model:
            self._set_path_status('Enable vision with the selected model first')
            return
        super().request_preview()

    def request_execution(self):
        if self.busy():
            self._set_path_status('Wait for current operation to finish')
            return
        if self.selected_model() != self.inference_model:
            self._set_path_status("Model changed; enable vision and generate path again")
            return
        super().request_execution()
        if self._execute_requested:
            self.prepare_motion_recording()
            if self.so101_handoff is not None:
                self.so101_handoff.monitor.phase = 'ur5e_folding'

    def update_detection(self, rgba, show_window=True):
        if getattr(self,'camera_reads_suspended',False): return
        if self.worker is not None or (self._frozen and not self._detect_requested): return
        frame = self.camera.get_current_frame()
        rgb = frame.get('rgb')
        if rgb is None: rgb = rgba
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.size == 0: return
        self.rgb_frame = rgb[..., :3].astype(np.uint8).copy()
        if self._detect_requested:
            cloth=getattr(host.lrbo.SCENE,'fabric_cloth',None)
            if cloth is not None and not cloth.ready:
                if time.monotonic()-getattr(self,'_last_settling_status',0)>1:
                    self._last_settling_status=time.monotonic()
                    self._set_path_status('Vision waiting for cloth to settle; capture will start automatically')
                return
            self._detect_requested = False
            self._frozen = True
            self.target_edge = None
            self.fabric_geometry = None
            try:
                depth = frame.get('distance_to_image_plane')
                if depth is None or np.asarray(depth).shape != self.rgb_frame.shape[:2]:
                    raise ValueError('Need aligned RGB/optical-Z depth from the same camera frame')
                depth = np.asarray(depth, dtype=np.float32).copy()
                depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
                if not np.any(depth > 0): raise ValueError('No valid depth pixels')
                scene = host.lrbo.SCENE
                self.captured_depth=depth.copy()
                if cloth is not None:self.captured_cloth_points=cloth.snapshot()
                self.captured_intrinsics = self.camera.get_intrinsics_matrix().copy()
                self.captured_world_base = scene.get_prim_world_matrix(self.stage, self.robot_base_path).copy()
                p, q = self.camera.get_world_pose(camera_axes='ros')
                world_camera = scene._matrix_from_rt(scene.quaternion_wxyz_to_matrix(q), p)
                self.captured_camera_gt = np.linalg.inv(self.captured_world_base) @ world_camera
                self.captured_cube_world = scene.get_prim_world_matrix(self.stage, '/GreenCube').copy()
                project = Path(os.environ.get('FABRIC_PROJECT', '/home/n/fabric_perception'))
                python = Path(os.environ.get('FABRIC_PYTHON', str(project/'experiments/nnunet_v2_AB/venv/bin/python')))
                if not python.is_file(): raise ValueError(f'Fabric Python missing: {python}')
                self.worker_directory = tempfile.TemporaryDirectory(prefix='isaac_fabric_')
                folder = Path(self.worker_directory.name)
                np.savez_compressed(folder/'frame.npz', rgb=self.rgb_frame, depth=depth)
                if os.environ.get('FABRIC_FRAME_DIAGNOSTICS'):
                    np.savez_compressed(os.environ['FABRIC_FRAME_DIAGNOSTICS'], rgb=self.rgb_frame, depth=depth)
                    print(f'RGB diagnostic range: {self.rgb_frame.min()}..{self.rgb_frame.max()}', flush=True)
                self.worker_log = open(folder/'worker.log', 'w+')
                # Isaac's LD/Python paths must not leak into the model environment.
                env = os.environ.copy()
                for name in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONEXE', 'LD_LIBRARY_PATH', 'LD_PRELOAD'):
                    env.pop(name, None)
                self.worker_started = time.monotonic()
                self.worker = subprocess.Popen([str(python), str(Path(__file__).with_name('fabric_worker.py')),
                    '--project', str(project), '--checkpoint', self.inference_model,
                    '--device', os.environ.get('FABRIC_DEVICE','cuda'), '--input', str(folder/'frame.npz'),
                    '--output', str(folder/'geometry.json')], env=env, stdout=self.worker_log, stderr=subprocess.STDOUT)
                self._set_path_status('Fabric RGB-D inference running; simulation remains responsive')
            except Exception as error:
                self._set_path_status(f'Fabric capture rejected: {error}')
        if show_window:
            self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(self.rgb_frame, cv2.COLOR_RGB2RGBA))

    def close(self):
        if self.motion_recording is not None:
            self.motion_recording.stop(self.world.current_time, "application closed")
        if self.so101_handoff is not None:
            self.so101_handoff.close()
        if self.folder_picker is not None: self.folder_picker.hide()
        if self.worker is not None:
            self.worker.terminate()
            try: self.worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.worker.kill(); self.worker.wait(timeout=2)
            self.worker = None
        if self.worker_log is not None: self.worker_log.close()
        if self.worker_directory is not None: self.worker_directory.cleanup()
        super().close()

    def prepare_motion_recording(self):
        if self.motion_recording is not None:
            return
        try:
            from motion_recording import MotionRecording

            size = (640, 480)
            self.high_res_review = self.so101_handoff is not None and os.environ.get('FABRIC_HIGH_RES_REVIEW') == '1'
            if self.high_res_review:
                self.motion_recording = MotionRecording.high_resolution_review(
                    self.camera, self.stage, host.lrbo.WORKSPACE_ROOT, host.lrbo.SCENE)
                return
            if self.so101_handoff is not None:
                from so101_video_overlay import CONTACT_FRAME_SIZE

                size = CONTACT_FRAME_SIZE
            self.motion_recording = MotionRecording(self.camera, self.stage, host.lrbo.WORKSPACE_ROOT,
                                                    wide_view=self.so101_handoff is not None, frame_size=size)
        except Exception as error:
            self.motion_recording = None
            self._execute_requested = False
            self._so101_replay_requested = False
            self._set_path_status(f'Recording setup failed: {error}')

    def process_commands(self):
        handoff = self.so101_handoff
        panel = getattr(self, 'so101_monitor_panel', None)
        if panel is not None:
            panel.update()
        button=getattr(self,'_cloth_reset_button',None)
        if button is not None:button.enabled=not (self.busy() or self._execute_requested or self._cloth_reset_requested)
        if self._so101_replay_requested:
            self.prepare_motion_recording()
        try:
            self._process_fabric_commands()
        finally:
            recording=self.motion_recording
            if recording is not None:
                active=((self.executor is not None and self.executor.active)
                        or (handoff is not None and handoff.active)
                        or (self.so101_trace is not None and self.so101_trace.active))
                try:
                    if active and recording.writer is None:
                        if handoff is not None:
                            handoff.monitor.start_recording()
                        recording.start(self.world.current_time)
                    if recording.writer is not None:
                        overlay = self.so101_recording_overlay if handoff is not None and not self.high_res_review else None
                        recording.tick(self.world.current_time, overlay=overlay)
                        if not active:
                            recording.stop(self.world.current_time, self._path_status.text)
                            if handoff is not None:
                                handoff.monitor.stop_recording()
                                if os.environ.get('ISAAC_HEADLESS') == '1' and os.environ.get('FABRIC_TEST_EXECUTE') == '1':
                                    from omni.kit.app import get_app

                                    get_app().post_quit()
                except Exception as error:
                    if self.executor is not None and self.executor.active:
                        self.executor.stop(f'Recording error: {error}')
                    if handoff is not None and handoff.active:
                        handoff.stop(f'Recording error: {error}')
                    if self.so101_trace is not None and self.so101_trace.active:
                        self.so101_trace.stop(f'Recording error: {error}')
                    try:recording.stop(self.world.current_time,f'recording error: {error}')
                    except Exception:pass
                    self._set_path_status(f'Recording error: {error}')

    def so101_recording_overlay(self, rgb, now):
        from so101_video_overlay import draw_recording_dashboard

        return draw_recording_dashboard(rgb, self.so101_handoff.monitor, now, tool_contact=True,
                                        combined_approach=True, title='UR5e fabric fold | SO-101 tabletop trace')

    def _process_fabric_commands(self):
        handoff = self.so101_handoff
        if handoff is not None and handoff.active:
            if self._stop_requested:
                self._stop_requested = False
                self._execute_requested = False
                handoff.stop('SO-101 stopped by user')
            else:
                handoff.tick()
            return
        if self._so101_replay_requested:
            self._so101_replay_requested = False
            if not self._stop_requested:
                try:
                    self.replay_so101()
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                    self._set_path_status(f'SO-101 replay rejected: {error}')
                return
        if self._cloth_reset_requested:
            self._reset_cloth()
            return
        cloth=getattr(host.lrbo.SCENE,'fabric_cloth',None)
        if cloth is not None:
            try:cloth.poll(float(self.world.current_time))
            except Exception as error:
                if self.executor is not None and self.executor.active:self.executor.stop(f'Cloth physics error: {error}')
                if self.so101_trace is not None and self.so101_trace.active:
                    self.so101_trace.stop(f'Cloth physics error: {error}')
                self._execute_requested=False
                if cloth.last_error!=str(error):
                    self._set_path_status(f'Cloth physics error: {error}')
                    cloth.last_error=str(error)
                return
        if self.so101_trace is not None and self.so101_trace.active:
            if self._stop_requested:
                self._stop_requested = False
                self._execute_requested = False
                self.so101_trace.stop('SO-101 stopped by user')
            else:
                self.so101_trace.tick()
            return
        if os.environ.get('FABRIC_AUTOPREVIEW') == '1' and not self._autopreview_started and self.world is not None and self.world.current_time > 2.:
            self._autopreview_started = True
            self.request_detection()
        if self.worker is not None and time.monotonic()-self.worker_started > 300:
            self.worker.kill()
        if self.worker is not None and self.worker.poll() is not None:
            try:
                if self.worker.returncode:
                    self.worker_log.flush(); self.worker_log.seek(0)
                    raise ValueError(self.worker_log.read()[-3000:])
                geometry = json.loads((Path(self.worker_directory.name)/'geometry.json').read_text())
                overlay, self.fabric_vectors = draw_vectors(self.rgb_frame, geometry)
                self.fabric_geometry = geometry
                # Recognition display must not depend on grasp target validity.
                self.target_edge = {'kind': 'fabric vectors'}
                self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))
                if os.environ.get("FABRIC_AUTOPREVIEW") == "1": self._preview_requested = True
                count = len(self.fabric_vectors['corner'])
                self._set_path_status(f'Vector geometry ready: {count} corners. '+('Generate path to measure four-corner short/long sides.' if count==4 else 'Path planning requires exactly 4 corners; enable vision again.'))
                print(f'Fabric model: {geometry["model"]}; threshold={geometry["threshold"]}', flush=True)
            except Exception as error:
                self._set_path_status(f'Fabric inference rejected: {error}')
            finally:
                self.worker = None
                self.worker_log.close(); self.worker_log = None
                self.worker_directory.cleanup(); self.worker_directory = None
        super().process_commands()
        self.start_so101_after_fold()

    def _invalidate_path(self):
        super()._invalidate_path()
        if self.so101_handoff is not None and self.so101_handoff.active:
            self.so101_handoff.stop('SO-101 stopped because the fabric path was invalidated')
        if self.so101_trace is not None and self.so101_trace.active:
            self.so101_trace.stop('SO-101 stopped because the fabric path was invalidated')
        if self.stage is not None:
            self.stage.RemovePrim('/PaperSlidePreview')
        if self.fabric_geometry is not None and self.rgb_frame is not None:
            overlay, _ = draw_vectors(self.rgb_frame, self.fabric_geometry)
            self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))

    def build_path_preview(self):
        self._invalidate_path()
        super().build_path_preview()
        from force_executor import ForcePaperExecutor
        previous=self.executor
        previous.close()
        self.executor=ForcePaperExecutor(previous.scene,self.stage,self.robot,self.world,self.robot_base_path,
                                        self.tool_path,previous.model,host,self._set_path_status,camera=self.camera,detector=self)
        plan = self.path_plan
        world_camera = plan['world_base'] @ plan['base_camera']
        overlay = draw_path(self.rgb_frame, self.fabric_geometry, plan, world_camera, self.captured_intrinsics)
        self._show_image(host.RGB_WINDOW_NAME, cv2.cvtColor(overlay, cv2.COLOR_RGB2RGBA))
        from pxr import UsdGeom, Gf
        # Raise only preview geometry so the thin cloth cannot hide the line.
        visible_contact = plan['contact'] + [0.,0.,.002]
        curve = UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/PaperSlidePreview/Contact'))
        curve.GetPointsAttr().Set([Gf.Vec3f(*map(float,p)) for p in visible_contact])
        curve.GetWidthsAttr().Set([.004])
        for name, point, color in [('Start',visible_contact[0],(0,1,1)),
                                    ('GraspCorner',visible_contact[-1],(1,0,.8))]:
            sphere=UsdGeom.Sphere.Define(self.stage,'/PaperSlidePreview/'+name)
            sphere.CreateRadiusAttr(.005)
            sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdGeom.XformCommonAPI(sphere.GetPrim()).SetTranslate(Gf.Vec3d(*map(float,point)))
        for name,key,color in [('UprightTCP','upright_tcp',(0.2,1,0.4)),('FoldTipArc','fold_tip',(1,.3,.7)),('FoldTCPArc','fold_tcp',(.4,.7,1))]:
            if key not in plan: continue
            points=plan[key]
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/'+name)
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if plan.get('axis_aimed_fold'):
            for label,index in [('Aim',plan['axis_alignment_index']),('Stop',-1)]:
                p=plan['fold_tcp'][index];z=plan['fold_rotations'][index,:,2]
                curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/ToolZ'+label)
                curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2])
                curve.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in [p,p+.08*z]])
                curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
                curve.CreateDisplayColorAttr([Gf.Vec3f(.1,1,.2)])
        if 'fold_stop_point' in plan:
            sphere=UsdGeom.Sphere.Define(self.stage,'/PaperSlidePreview/FoldStopBeforeTable')
            sphere.CreateRadiusAttr(.005);sphere.CreateDisplayColorAttr([Gf.Vec3f(1,.2,.1)])
            UsdGeom.XformCommonAPI(sphere.GetPrim()).SetTranslate(Gf.Vec3d(*map(float,plan['fold_stop_point'])))
        if 'inset_edge_world' in plan:
            points=plan['inset_edge_world']+[0.,0.,.002]
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/InsetEdge30mm')
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.004]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(.7,.2,1)])
        if 'approach_tcp' in plan:
            points=plan['approach_tcp']
            curve=UsdGeom.BasisCurves.Define(self.stage,'/PaperSlidePreview/ValidatedApproach')
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points])
            curve.CreateWidthsAttr([.003]);curve.SetWidthsInterpolation('constant')
            curve.CreateDisplayColorAttr([Gf.Vec3f(1,1,0)])
        command = ('Fold → SO-101 trace' if getattr(host.lrbo.SCENE, 'so101', None) is not None
                   else 'Execute motion')
        self._set_path_status(f'IK VALIDATED PREVIEW: observed edge {plan["short_edge_length_m"]*100:.1f} cm; target={plan["target_source"]}; 35 degree approach; slide at 1-2 N; close then lift 20 mm; aim at axis; rotate across axis to 120 degrees with local tool Z twist {plan["fold_tool_z_twist_deg"][-1]:+.1f} degrees and HOLD. Select {command} to move.')
        if os.environ.get('FABRIC_TEST_EXECUTE') == '1': self.request_execution()

    def make_contact_plan(self, model, world_camera, table):
        if self.fabric_geometry is None: raise ValueError('Run fabric inference first')
        scene=host.lrbo.SCENE
        from workspace_surface import pixels_on_surface,fit_contact_plan
        surface=getattr(scene,'fabric_surface',None)
        cloth=getattr(scene,'fabric_cloth',None)
        if cloth is not None:
            from cloth_perception import pixels_on_cloth
            project=lambda pixels:pixels_on_cloth(pixels,self.captured_depth,self.captured_intrinsics,world_camera,surface)
            edge_project=lambda pixels:pixels_on_cloth(pixels,self.captured_depth,self.captured_intrinsics,
                                                       world_camera,surface,radius=2,minimum_gap=-.002)
        else:
            project=lambda pixels:pixels_on_surface(pixels,self.captured_intrinsics,world_camera,surface) if surface is not None else pixels_on_table(pixels,self.captured_intrinsics,world_camera,table+.0005)
            edge_project=project
        candidates=short_edge_targets(self.fabric_geometry,self.captured_intrinsics,world_camera,
                                      table+.0005,self.captured_world_base[:2,3],projector=project,edge_projector=edge_project)
        print(f'Four-corner side lengths (m): {candidates[0]["observed_edge_lengths_m"]}; shortest band only; long-edge fallback disabled',flush=True)
        _,axis,roll,_=model.closed_tip(scene.ROBOTIQ_JOINT_MULTIPLIERS)
        errors=[]
        for candidate_index,candidate in enumerate(candidates):
            checker=None
            try:
                points=project(candidate['pixels'])
                edge=candidate['world_edge'][1]-candidate['world_edge'][0];edge[2]=0.;edge=unit(edge)
                inward=points[2]-points[0];inward[2]=0.;inward=unit(inward)
                rotation,_,_=tool_orientation(edge,[0,0,1],axis,roll,35.,toward=inward)
                direction=unit(np.cross([0,0,1],edge))
                if direction@inward<0:direction*=-1
                # The cloth can deform during insertion; its resting shape is
                # not a rigid obstacle or a required free gap below the pad.
                insertion=.003 if cloth is not None else 0.
                along_insertion=.003 if cloth is not None else 0.
                target,along_direction=offset_grasp_target(candidate['world_edge'],points[0],direction,insertion,along_insertion)
                plan=contact_at_target(model,scene.ROBOTIQ_JOINT_MULTIPLIERS,target,rotation,direction,table,
                                       outside_distance=.02+insertion,front_direction=direction)
                if surface is not None:fit_contact_plan(plan,model,scene.ROBOTIQ_JOINT_MULTIPLIERS,surface)
                plan['insertion_m']=insertion
                plan['along_edge_offset_m']=along_insertion
                plan['along_edge_direction']=along_direction.copy()
                plan['detected_cloth_corner']=points[0].copy()
                plan['approach_angle_deg']=35.
                plan['force_guided']=True
                plan['selected_edge_world']=candidate['world_edge'].copy()
                plan['inset_edge_world']=inward_offset_segment(candidate['world_edge'],direction,.03)
                plan['inset_distance_m']=.03
                # A real sheet needs room below the jaws: retain the original
                # 3 mm margin, plus sheet thickness and 3 mm deformation room.
                fold_clearance=.003 if cloth is None else .006+cloth.thickness
                twist=corner_tool_z_twist(candidate['world_edge'],points[0],direction)
                append_axis_aimed_fold(plan,model,scene.ROBOTIQ_JOINT_MULTIPLIERS,
                                       clearance_m=fold_clearance,surface=surface,stop_angle_deg=120.,tool_z_twist_deg=twist,lift_height_m=.02)
                plan['inset_edge_world']=plan['fold_axis'].copy()
                plan.update(world_base=self.captured_world_base.copy(),paper_pose=self.captured_cube_world.copy())
                if os.environ.get('FABRIC_PLAN_DIAGNOSTICS_DIR'):
                    folder=Path(os.environ['FABRIC_PLAN_DIAGNOSTICS_DIR']);folder.mkdir(parents=True,exist_ok=True)
                    import pickle
                    with (folder/f'candidate_{candidate_index}.pkl').open('wb') as stream:pickle.dump(plan,stream)
                checker=PaperExecutor(scene,self.stage,self.robot,self.world,self.robot_base_path,self.tool_path,model,host,self._set_path_status)
                checker.preflight(plan)
                plan['short_edge_length_m']=candidate['length_m']
                plan['edge_method']=candidate['edge_method']
                plan['selected_edge_polyline_world']=candidate['world_polyline'].copy()
                plan['target_source']=candidate['target_source']
                self.target_pixels=candidate['pixels']
                print(f'BOUNDARY EDGE selected: {candidate["length_m"]:.4f}m; source={candidate["target_source"]}; length_rank={candidate["length_rank"]}; candidate={candidate_index}; inward={direction.tolist()}; insertion={plan["insertion_m"]*1000:.1f} mm; along edge={plan["along_edge_offset_m"]*1000:.1f} mm; edge method={plan["edge_method"]}; lift={plan["lift_height_m"]*1000:.0f} mm; local tool Z twist={plan["fold_tool_z_twist_deg"][-1]:.2f} deg; resting-cloth gap gate disabled',flush=True)
                return plan
            except ValueError as error:
                errors.append(f'short-edge corner {candidate_index}: {error}')
                print(f'Candidate rejected: {errors[-1]}',flush=True)
            finally:
                if checker is not None:checker.close()
        raise ValueError('No feasible short-edge grasp (long-edge fallback disabled). '+' | '.join(errors))


FABRIC_CLOTH_SIZE = np.array([.50, .25, .0002])


def cloth_pose(scene, size, *, reset=False):
    fixed = getattr(scene, 'so101', None) is not None
    if fixed:
        xy = np.asarray(SO101_CLOTH_CENTER)
        yaw = np.radians(SO101_CLOTH_YAW_DEG)
    else:
        from cloth_spawn import sample_cloth_pose
        xy, yaw = sample_cloth_pose(scene.WORKSPACE_CENTER, [scene.TABLE_WIDTH, scene.TABLE_DEPTH],
                                   size, np.random.default_rng())
    allow_test_pose = fixed or not reset
    if allow_test_pose and 'FABRIC_TEST_YAW_DEG' in os.environ:
        yaw=np.radians(float(os.environ['FABRIC_TEST_YAW_DEG']))
    rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    available=np.minimum(np.array([scene.TABLE_WIDTH,scene.TABLE_DEPTH])/2-np.abs(rotation)@(size[:2]/2)-.04,[.08,.04])
    xy=np.clip(xy,scene.WORKSPACE_CENTER[:2]-available,scene.WORKSPACE_CENTER[:2]+available)
    if allow_test_pose and os.environ.get('FABRIC_TEST_CENTER_XY'):
        xy=np.fromstring(os.environ['FABRIC_TEST_CENTER_XY'],sep=',')
        if xy.shape!=(2,) or np.any(abs(xy-scene.WORKSPACE_CENTER[:2])>available):
            raise ValueError('Test cloth center is outside allowed workspace')
    return xy, yaw


def spawn_fabric_proxy(world, stage, *, reset=False):
    scene = host.lrbo.SCENE
    if not reset:
        from reference_gripper import install_pad_material
        install_pad_material(stage)
        if os.environ.get('ISAAC_HEADLESS') == '1':
            from pxr import UsdLux
            light = UsdLux.DomeLight.Define(stage, '/FabricHeadlessLight')
            light.CreateIntensityAttr(1000.)
    size = FABRIC_CLOTH_SIZE
    xy, yaw = cloth_pose(scene, size, reset=reset)
    from workspace_surface import create_cloth_proxy
    proxy=create_cloth_proxy(world,stage,scene,xy,yaw,size,scene.fabric_surface)
    mode = 'deformable' if getattr(scene, 'fabric_cloth', None) is not None else 'visual only'
    print(f'White fabric ({mode}): 0.50 x 0.25 m; center={xy.tolist()}; yaw={np.degrees(yaw):.1f}', flush=True)
    return proxy


def import_so101(scene, output_directory):
    from so101_trace import URDF

    urdf = URDF
    config = scene.URDFImporterConfig(
        urdf_path=str(urdf),
        usd_path=output_directory,
        fix_base=True,
        robot_type='Manipulator',
    )
    usd_path = scene.URDFImporter(config).import_urdf()
    if not usd_path:
        raise RuntimeError(f'SO-101 USD conversion failed for {urdf}')
    return usd_path


def add_so101(scene, stage, usd_path, *, mount_offset=(.51, -.17)):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    # Keep the mount on the side of the table, closer to the short-edge work area.
    x, y = scene.WORKSPACE_CENTER[:2] + np.asarray(mount_offset)
    # The upstream base mesh extends 2.4 mm below the URDF origin.
    z = float(scene.fabric_surface.height_xy([x, y])) + 0.0024
    mount = UsdGeom.Xform.Define(stage, '/World/SO101')
    mount.AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), z))
    mount.AddRotateZOp().Set(180.0)
    robot = stage.DefinePrim('/World/SO101/Robot')
    robot.GetReferences().AddReference(usd_path)
    robot.GetVariantSet('Physics').SetVariantSelection('physx')
    prims = list(Usd.PrimRange(robot))
    articulation = next((prim for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    if articulation is None:
        raise RuntimeError(f'SO-101 articulation missing from {usd_path}')
    joints = [prim for prim in prims if prim.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 6:
        raise RuntimeError(f'Expected six SO-101 joints, found {len(joints)} in {usd_path}')
    for joint in joints:
        drive = UsdPhysics.DriveAPI.Apply(joint, 'angular')
        # USD angular drives use degrees. Keep the imported actuator force limits.
        is_jaw = joint.GetName() == 'gripper'
        drive.CreateStiffnessAttr((5.0 if is_jaw else 550.0) * np.pi / 180.0)
        drive.CreateDampingAttr((0.35 if is_jaw else 12.0) * np.pi / 180.0)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTypeAttr('force')
    print(f'SO-101 mounted at {mount.GetPath()} ({x:.3f}, {y:.3f}, {z:.3f}) m', flush=True)
    return str(articulation.GetPath())


def configure_fabric_scene(scene, so101_output_directory=None, *, physics_hz=240, so101_handoff=False):
    if os.environ.get("ISAAC_HEADLESS") == "1": scene.create_d435_viewport = lambda: None
    # Convert before the host opens the UR5e stage. The importer can use its own USD stage.
    so101_usd = import_so101(scene, so101_output_directory) if so101_output_directory else None
    original_world=scene.World
    def force_tracking_world(*args,**kwargs):
        kwargs.update(physics_dt=1./physics_hz,rendering_dt=1./60.)
        params=dict(kwargs.get('sim_params') or {})
        params.update(enable_scene_query_support=True,use_gpu_pipeline=False)
        kwargs['sim_params']=params
        world=original_world(*args,**kwargs)
        physics=world.get_physics_context()
        gpu=os.environ.get('FABRIC_DEFORMABLE','1')!='0'
        physics.enable_gpu_dynamics(gpu);physics.set_broadphase_type('GPU' if gpu else 'MBP')
        return world
    scene.World=force_tracking_world
    scene.TABLE_WIDTH = 1.40
    scene.TABLE_DEPTH = 1.00
    scene.UR5E_BASE_POSITION = np.array([scene.WORKSPACE_CENTER[0],
        scene.WORKSPACE_CENTER[1]-scene.TABLE_DEPTH/2,
        scene.TABLE_HEIGHT+scene.TABLE_THICKNESS], dtype=np.float32)
    scene.UR5E_BASE_YAW_DEG = 90.
    scene.CAMERA_POSITION = np.array([scene.WORKSPACE_CENTER[0], .65, .85], dtype=np.float32)
    scene.CAMERA_TARGET = np.array([scene.WORKSPACE_CENTER[0], .08,
        scene.TABLE_HEIGHT+scene.TABLE_THICKNESS], dtype=np.float32)
    def create_uneven_workspace(world,stage):
        from workspace_surface import WorkspaceSurface
        if 'FABRIC_SURFACE_SEED' in os.environ:
            seed = int(os.environ['FABRIC_SURFACE_SEED'])
        elif so101_usd:
            seed = SO101_SURFACE_SEED
        else:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        scene.fabric_surface=WorkspaceSurface(seed,scene.WORKSPACE_CENTER[:2],scene.TABLE_HEIGHT+scene.TABLE_THICKNESS)
        metadata=scene.fabric_surface.install(stage)
        if so101_usd:
            from isaacsim.core.prims import Articulation

            mount_offset = SO101_FOLD_MOUNT_OFFSET if so101_handoff else (.51, -.17)
            root = add_so101(scene, stage, so101_usd, mount_offset=mount_offset)
            scene.so101 = world.scene.add(Articulation(prim_paths_expr=root, name='so101'))
            if so101_handoff:
                from so101_fold_handoff import SO101FoldHandoff

                scene.so101_contact_config = SO101FoldHandoff.contact_config(
                    stage, scene.fabric_surface, scene.find_robot_root(stage))
        folder=host.lrbo.WORKSPACE_ROOT/'logs';folder.mkdir(exist_ok=True)
        (folder/f'fabric_surface_{seed}.json').write_text(json.dumps(metadata,indent=2))
        print(f'Uneven table: bending-gap seed={seed}; gap={scene.fabric_surface.source.gap*1000:.3f} mm; step={scene.fabric_surface.source.step*1000:.3f} mm; stiffness=18000 damping=120',flush=True)
    scene.create_workspace=create_uneven_workspace
    original_create_camera = scene.create_d435

    def create_zoomed_camera():
        camera = original_create_camera()
        camera.set_focal_length(1.88 * 2.30)
        return camera

    scene.create_d435 = create_zoomed_camera
    print('Fabric scene: table 1.40 x 1.00 m; base at long-edge center; oblique camera from opposite side', flush=True)
    return install_fabric_initial_pose(scene)


# Native Isaac joint order: shoulder pan/lift, elbow, wrist 1/2/3.
FABRIC_INITIAL_JOINTS_DEG = np.array([90., -90., 90., -90., -90., 0.])
SO101_PARK_RAD = dict(shoulder_pan=0., shoulder_lift=-1.30, elbow_flex=1.30,
                     wrist_flex=1.30, wrist_roll=0., gripper=0.)


def install_fabric_initial_pose(scene):
    """Initialize before the detector/UI starts; preserve other scene modes."""
    original_finalize = scene.finalize_ur5e_articulation

    def finalize_with_clear_view(robot):
        result = original_finalize(robot)
        _, arm_indices, gripper_indices, _, _ = result
        positions = np.asarray(robot.get_joint_positions()).copy()
        positions[arm_indices] = np.radians(FABRIC_INITIAL_JOINTS_DEG)
        positions[gripper_indices] = 0.
        from reference_gripper import GRIPPER_STIFFNESS,GRIPPER_DAMPING
        controller=robot.get_articulation_controller()
        kp,kd=controller.get_gains();kp=np.asarray(kp).reshape(-1).copy();kd=np.asarray(kd).reshape(-1).copy()
        kp[gripper_indices]=GRIPPER_STIFFNESS;kd[gripper_indices]=GRIPPER_DAMPING
        controller.set_gains(kps=kp,kds=kd,save_to_usd=False)
        robot.set_joints_default_state(positions=positions, velocities=np.zeros_like(positions))
        robot.set_joint_positions(positions)
        robot.set_joint_velocities(np.zeros_like(positions))
        robot.get_articulation_controller().apply_action(scene.ArticulationAction(joint_positions=positions))
        so101 = getattr(scene, 'so101', None)
        if so101 is not None:
            pose = SO101_PARK_RAD
            if getattr(scene, 'so101_contact_config', None) is not None:
                pose = SO101_PARK_RAD | {'shoulder_pan': SO101_FOLD_PARK_PAN_RAD}
            park = np.array([[pose[name] for name in so101.dof_names]])
            zero = np.zeros_like(park)
            so101.set_joints_default_state(positions=park, velocities=zero)
            so101.set_joint_positions(park)
            so101.set_joint_velocities(zero)
            so101.set_joint_position_targets(park)
            print('SO-101 parked in a low folded pose before UR5e motion', flush=True)
        print(f'Fabric initial pose (Isaac native degrees): {FABRIC_INITIAL_JOINTS_DEG.tolist()}', flush=True)
        return result

    scene.finalize_ur5e_articulation = finalize_with_clear_view
    return scene


if __name__ == '__main__':
    original_load_scene = host.lrbo._load_scene_module
    host.PATH_ARM_STIFFNESS = 100000.0
    host.PATH_ARM_DAMPING = 2000.0
    host._start_detection_control_gui = lambda _scene: {'refresh': lambda: None}
    host.CubeEdgeDetector = FabricDetector
    host.spawn_random_green_cube = spawn_fabric_proxy
    with ExitStack() as assets:
        so101_output = None
        if os.environ.get('FABRIC_SO101') == '1':
            so101_output = assets.enter_context(tempfile.TemporaryDirectory(prefix='isaac-so101-'))
            os.environ.setdefault('FABRIC_RECORDING_DIR', str(host.lrbo.WORKSPACE_ROOT / 'isaac_sim/recordings/so101_fold_motion'))
        host.lrbo._load_scene_module = lambda: configure_fabric_scene(
            original_load_scene(), so101_output, physics_hz=480 if so101_output else 240,
            so101_handoff=so101_output is not None)
        host.main()
