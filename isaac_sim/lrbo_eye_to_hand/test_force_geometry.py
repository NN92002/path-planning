import unittest
from types import SimpleNamespace
import numpy as np
from run_paper_slide import PaperExecutor
from contact_tracking import measured_gripper_clearance

class ForceGeometryTests(unittest.TestCase):
    def setup_executor(self):
        e=PaperExecutor.__new__(PaperExecutor)
        e.arm_indices=np.array([0])
        e.solver=SimpleNamespace(get_joint_names=lambda:['q'])
        e.scene=SimpleNamespace(ROBOTIQ_JOINT_MULTIPLIERS={},TABLE_HEIGHT=.03,TABLE_THICKNESS=0.,
            WORKSPACE_CENTER=np.zeros(3),TABLE_WIDTH=1.,TABLE_DEPTH=1.)
        e.model=SimpleNamespace(pose=lambda *args:np.eye(4))
        return e
    def test_virtual_gripper_allowance_does_not_relax_arm_or_normal_preflight(self):
        e=self.setup_executor();plan={'world_base':np.eye(4),'pad':'robotiq_right_inner_finger_pad'}
        vertices=np.array([[0.,0.,.02]])
        args=(np.zeros(1),np.zeros(1),plan,[('robotiq_right_inner_finger',vertices)],np.array([-1.]),np.array([1.]))
        with self.assertRaises(ValueError):e._checked_target(*args)
        e._checked_target(*args,contact_tolerance=.025,compliant_gripper=True)
        arm_args=(*args[:3],[('wrist_3_link',vertices)],*args[4:])
        with self.assertRaises(ValueError):e._checked_target(*arm_args,contact_tolerance=.025,compliant_gripper=True)
        actual_model=SimpleNamespace(pose=lambda *args:np.eye(4),collision_vertices=lambda:[('robotiq_right_inner_finger',vertices)])
        self.assertAlmostEqual(measured_gripper_clearance(actual_model,['q'],[0.],np.eye(4),.03),-.01)

if __name__=='__main__':unittest.main()
