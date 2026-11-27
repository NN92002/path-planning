import unittest
import numpy as np
from cloth_spawn import sample_cloth_pose


class ClothPlacementTests(unittest.TestCase):
    def test_each_new_cloth_moves_and_rotates_within_table_margin(self):
        rng=np.random.default_rng(1234);previous=np.array([.45,0.]);yaw=0.
        for _ in range(100):
            xy,new_yaw=sample_cloth_pose([.45,0.],[1.4,1.],[.5,.25],rng,previous,yaw)
            self.assertGreaterEqual(np.linalg.norm(xy-previous),.02)
            angle=abs((new_yaw-yaw+np.pi/2)%np.pi-np.pi/2)
            self.assertGreaterEqual(angle,np.radians(10.))
            rotation=np.array([[np.cos(new_yaw),-np.sin(new_yaw)],[np.sin(new_yaw),np.cos(new_yaw)]])
            corners=np.array([[-.25,-.125],[-.25,.125],[.25,-.125],[.25,.125]])@rotation.T+xy
            self.assertTrue(np.all(abs(corners-[.45,0.])<=np.array([.7,.5])-.04+1e-12))
            previous=xy;yaw=new_yaw

    def test_impossible_table_rejects_instead_of_spawning_off_table(self):
        with self.assertRaisesRegex(ValueError,'workspace'):
            sample_cloth_pose([0,0],[.1,.1],[.5,.25],np.random.default_rng(0))
