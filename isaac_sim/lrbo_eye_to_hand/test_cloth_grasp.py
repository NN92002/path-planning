import unittest
import itertools
import numpy as np
from cloth_grasp import ClothGraspMonitor
from cloth_geometry import tetra_material_points

class Model:
    def collision_vertices(self):
        cube=np.array(list(itertools.product([-.005,.005],repeat=3)))
        return [('left',cube),('right',cube)]

class ClothGraspTests(unittest.TestCase):
    def setUp(self):
        self.monitor=ClothGraspMonitor(Model(),['left','right'])
        self.pads={name:np.eye(4) for name in ['left','right']}
        self.pads['left'][0,3]=-.0054;self.pads['right'][0,3]=.0054
        self.points=np.array([[0.,-.002,0.],[0.,.002,0.]])
    def test_real_material_must_lift_with_gripper(self):
        self.assertTrue(self.monitor.update(self.points,self.pads,np.eye(4),True))
        self.assertFalse(self.monitor.verified)
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        self.monitor.update(self.points+[0,0,.004],self.pads,tool,True,capture=False)
        self.assertTrue(self.monitor.verified)
    def test_empty_close_cannot_be_verified(self):
        self.assertFalse(self.monitor.update(self.points+[.03,0,0],self.pads,np.eye(4),True))
        self.assertIsNone(self.monitor.ids)
    def test_cloth_left_on_table_is_not_a_lift(self):
        self.monitor.update(self.points,self.pads,np.eye(4),True)
        tool=np.eye(4);tool[2,3]=.01
        for matrix in self.pads.values():matrix[2,3]=.01
        self.monitor.update(self.points,self.pads,tool,True,capture=False)
        self.assertFalse(self.monitor.verified)
    def test_material_is_selected_at_end_of_closure(self):
        points=np.concatenate([self.points,self.points+[.03,0,0]])
        self.monitor.update(points,self.pads,np.eye(4),True)
        final=points[[2,3,0,1]].copy()
        self.monitor.update(final,self.pads,np.eye(4),True)
        np.testing.assert_array_equal(self.monitor.ids,[2,3])
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        self.monitor.update(final+[0,0,.004],self.pads,tool,True,capture=False)
        self.assertTrue(self.monitor.verified)
    def test_contact_lost_before_closure_finishes_is_rejected(self):
        self.monitor.update(self.points,self.pads,np.eye(4),True)
        self.monitor.update(self.points+[.03,0,0],self.pads,np.eye(4),True)
        self.assertIsNone(self.monitor.ids)
    def test_sliding_inside_long_pad_is_still_a_physical_grasp(self):
        class LongPadModel:
            def collision_vertices(self):
                cube=np.array(list(itertools.product([-.005,.005],[-.02,.02],[-.005,.005])))
                return [('left',cube),('right',cube)]
        monitor=ClothGraspMonitor(LongPadModel(),['left','right'])
        monitor.update(self.points,self.pads,np.eye(4),True)
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        monitor.update(self.points+[0,.007,.004],self.pads,tool,True,capture=False)
        self.assertTrue(monitor.verified)
    def test_contact_between_sparse_vertices_is_observed(self):
        tet=np.array([[-.02,-.003,-.001],[.02,-.003,.001],[-.02,.003,.001],[.02,.003,-.001]])
        nodes=np.r_[tet+[0,-.002,0],tet+[0,.002,0]]
        elements=np.array([[0,1,2,3],[4,5,6,7]])
        raw=ClothGraspMonitor(Model(),['left','right'])
        self.assertFalse(raw.update(nodes,self.pads,np.eye(4),True))
        material=tetra_material_points(nodes,elements)
        self.assertTrue(self.monitor.update(material,self.pads,np.eye(4),True))
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        lifted=tetra_material_points(nodes+[0,0,.004],elements)
        self.monitor.update(lifted,self.pads,tool,True,capture=False)
        self.assertTrue(self.monitor.verified)
    def test_contact_can_roll_to_other_material_on_the_same_cloth(self):
        points=np.r_[self.points,self.points+[.03,0,0]]
        monitor=ClothGraspMonitor(Model(),['left','right'],points)
        monitor.update(points,self.pads,np.eye(4),True)
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        rolled=points[[2,3,0,1]]+[0,0,.004]
        monitor.update(rolled,self.pads,tool,True,capture=False)
        self.assertTrue(monitor.verified)
    def test_new_contact_must_lift_relative_to_its_own_initial_height(self):
        points=np.r_[self.points,self.points+[.03,0,.004]]
        monitor=ClothGraspMonitor(Model(),['left','right'],points)
        monitor.update(points,self.pads,np.eye(4),True)
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        rolled=np.r_[self.points+[.03,0,0],self.points+[0,0,.004]]
        monitor.update(rolled,self.pads,tool,True,capture=False)
        self.assertFalse(monitor.verified)
    def test_lowering_held_cloth_during_fold_does_not_erase_the_lift(self):
        self.monitor.update(self.points,self.pads,np.eye(4),True)
        tool=np.eye(4);tool[2,3]=.004
        for matrix in self.pads.values():matrix[2,3]=.004
        self.monitor.update(self.points+[0,0,.004],self.pads,tool,True,capture=False)
        self.assertTrue(self.monitor.verified)
        for matrix in self.pads.values():matrix[2,3]=0.
        self.monitor.update(self.points,self.pads,np.eye(4),True,capture=False)
        self.assertTrue(self.monitor.verified)

if __name__=='__main__':unittest.main()
