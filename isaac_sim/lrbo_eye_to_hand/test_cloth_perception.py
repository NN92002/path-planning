import unittest
import numpy as np
from cloth_perception import pixels_on_cloth

class FlatSurface:
    def height_xy(self,xy,bridge_gap=False):
        return np.zeros(np.asarray(xy).shape[:-1])

class ClothDepthTests(unittest.TestCase):
    def setUp(self):
        self.camera=np.diag([1.,-1.,-1.,1.]);self.camera[2,3]=1.
        self.K=np.array([[100.,0,10],[0,100.,10],[0,0,1.]])
    def test_raised_corner_uses_measured_depth(self):
        depth=np.ones((21,21));depth[10,10]=.985
        point=pixels_on_cloth([[10,10]],depth,self.K,self.camera,FlatSurface())[0]
        np.testing.assert_allclose(point,[0,0,.015],atol=1e-12)
    def test_flat_detected_target_is_accepted_without_height_requirement(self):
        point=pixels_on_cloth([[10,10]],np.ones((21,21)),self.K,self.camera,FlatSurface())[0]
        np.testing.assert_allclose(point,[0,0,0],atol=1e-12)
    def test_thin_flat_cloth_uses_its_actual_depth(self):
        point=pixels_on_cloth([[10,10]],np.full((21,21),.99975),self.K,self.camera,FlatSurface())[0]
        np.testing.assert_allclose(point,[0,0,.00025],atol=1e-12)
    def test_depth_far_below_table_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError,'No valid surface depth'):
            pixels_on_cloth([[10,10]],np.full((21,21),1.01),self.K,self.camera,FlatSurface())
    def test_boundary_length_can_use_flat_surface_depth(self):
        points=pixels_on_cloth([[10,10]],np.ones((21,21)),self.K,self.camera,FlatSurface(),minimum_gap=-.002)
        np.testing.assert_allclose(points,[[0,0,0]],atol=1e-12)
    def test_invalid_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            pixels_on_cloth([[10,10]],np.full((21,21),np.nan),self.K,self.camera,FlatSurface())

if __name__=='__main__':unittest.main()
