"""Reset must invalidate captures, reject active motion and recover after errors."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
from run_fabric_slide import FabricDetector,host


class ResetUITests(unittest.TestCase):
    def setUp(self):
        self.detector=FabricDetector(camera=SimpleNamespace(resume=Mock()))
        self.detector.world=SimpleNamespace(is_playing=lambda:True)
        self.cloth=SimpleNamespace(reset=Mock(),poll=Mock(side_effect=ValueError('old penetration error')))
        self.scene=patch.object(host.lrbo,'SCENE',SimpleNamespace(fabric_cloth=self.cloth,WORKSPACE_CENTER=[.45,0,0],TABLE_WIDTH=1.4,TABLE_DEPTH=1.))
        self.scene.start();self.addCleanup(self.scene.stop)

    def test_reset_clears_geometry_path_capture_and_pending_commands(self):
        d=self.detector
        d.fabric_geometry={'corner':[]};d.path_plan={'old':True};d.captured_depth=object()
        d._preview_requested=True;d._detect_requested=True
        d.request_cloth_reset()
        self.assertTrue(d._cloth_reset_requested)
        replacement=object()
        with patch('cloth_spawn.regenerate_cloth',return_value=replacement) as regenerate:
            d._process_fabric_commands()
            regenerate.assert_called_once_with(d.world,d.stage,self.cloth,[.45,0,0],[1.4,1.])
        self.assertIs(host.lrbo.SCENE.fabric_cloth,replacement)
        self.cloth.reset.assert_not_called()
        self.cloth.poll.assert_not_called()
        self.assertIsNone(d.path_plan);self.assertIsNone(d.fabric_geometry)
        self.assertFalse(hasattr(d,'captured_depth'))
        self.assertFalse(d._detect_requested);self.assertFalse(d._preview_requested)
        self.assertFalse(d._cloth_reset_requested)
        d.camera.resume.assert_called_once()

    def test_active_motion_or_inference_cannot_reset(self):
        d=self.detector
        d.executor=SimpleNamespace(active=True)
        d.request_cloth_reset();self.assertFalse(d._cloth_reset_requested)
        d.executor=None;d.worker=object()
        d.request_cloth_reset();self.assertFalse(d._cloth_reset_requested)
        self.cloth.reset.assert_not_called()

    def test_queued_motion_and_paused_simulation_cannot_reset(self):
        d=self.detector;d._execute_requested=True
        d.request_cloth_reset();self.assertFalse(d._cloth_reset_requested)
        d._execute_requested=False;d.world.is_playing=lambda:False
        d.request_cloth_reset();self.assertFalse(d._cloth_reset_requested)
