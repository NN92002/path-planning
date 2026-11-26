import unittest
import numpy as np
from point_control import point_reached

class PointControlTests(unittest.TestCase):
    def fk(self,q):return np.array([q[0],q[1],q[2]]),np.eye(3)
    def test_convergence_uses_actual_pose_and_main_finger(self):
        target=np.zeros(5)
        self.assertTrue(point_reached(target,target,3,0,self.fk))
        actual=target.copy();actual[0]=.001
        self.assertFalse(point_reached(actual,target,3,0,self.fk))
        actual=target.copy();actual[3]=.01
        self.assertFalse(point_reached(actual,target,3,0,self.fk))
        actual=target.copy();actual[4]=.03
        self.assertTrue(point_reached(actual,target,3,0,self.fk))
    def test_invalid_joint_state_is_not_a_reached_point(self):
        with self.assertRaises(ValueError):point_reached([np.nan]*5,np.zeros(5),3,0,self.fk)

if __name__=='__main__':unittest.main()
