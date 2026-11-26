import unittest
import numpy as np
from cloth_geometry import CornerShape,cloth_grid,extrude_sheet

class ClothGeometryTests(unittest.TestCase):
    def test_four_corners_are_raised_and_seeded(self):
        a=CornerShape.random([.5,.25],1002);b=CornerShape.random([.5,.25],1002)
        np.testing.assert_array_equal(a.heights,b.heights)
        h=a.height(a.corners)
        self.assertTrue(np.all(h>=.018));self.assertTrue(np.all(h<=.024001))
        self.assertLess(a.height([[0.,0.]])[0],.00001)
        self.assertTrue(np.all(a.height([[.22,.1],[-.22,-.1]])>0.))
    def test_physical_mesh_is_covered_by_consistent_triangles(self):
        xy,faces=cloth_grid([.5,.25])
        self.assertEqual(set(faces.ravel()),set(range(len(xy))))
        area=np.cross(xy[faces[:,1]]-xy[faces[:,0]],xy[faces[:,2]]-xy[faces[:,0]])/2
        self.assertTrue(np.all(area>0.))
        self.assertAlmostEqual(area.sum(),.125)
        np.testing.assert_allclose(xy.min(0),[-.25,-.125]);np.testing.assert_allclose(xy.max(0),[.25,.125])
    def test_thin_sheet_tetrahedra_have_positive_volume_and_join(self):
        from collections import Counter
        xy,faces=cloth_grid([.05,.025],spacing=.006)
        points,tets=extrude_sheet(np.c_[xy,np.zeros(len(xy))],faces)
        volumes=np.linalg.det(points[tets[:,1:]]-points[tets[:,0,None]])/6
        self.assertTrue(np.all(volumes>0))
        self.assertAlmostEqual(volumes.sum(),.05*.025*.0008,places=12)
        uses=Counter(tuple(sorted(face)) for tet in tets for face in
                     [tet[[0,1,2]],tet[[0,1,3]],tet[[0,2,3]],tet[[1,2,3]]])
        self.assertEqual(set(uses.values()),{1,2})
        expected=2*len(faces)+2*(2*(len(np.unique(xy[:,0]))-1)+2*(len(np.unique(xy[:,1]))-1))
        self.assertEqual(sum(count==1 for count in uses.values()),expected)

if __name__=='__main__':unittest.main()
