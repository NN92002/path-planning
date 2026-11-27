import unittest
import numpy as np
from fabric_short_edge import short_edge_targets, inward_offset_segment

class ShortSideTests(unittest.TestCase):
    def scene(self,corners=None):
        points=np.array([[195,178],[445,178],[445,303],[195,303]],float)
        geometry={'corner':points.tolist() if corners is None else corners,'outer edge':[]}
        k=np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
        camera=np.diag([1.,-1.,-1.,1.]);camera[2,3]=1.
        return geometry,k,camera

    def test_four_corners_work_in_any_input_order(self):
        from itertools import permutations
        geometry,k,camera=self.scene();corners=np.asarray(geometry['corner'])
        for order in permutations(range(4)):
            geometry['corner']=corners[list(order)].tolist()
            candidates=short_edge_targets(geometry,k,camera,0.,[0,0])
            self.assertEqual(len(candidates),4)
            self.assertEqual(len(set(c['edge_index'] for c in candidates)),2)
            for c in candidates:
                self.assertAlmostEqual(c['length_m'],.25)
                self.assertEqual(c['target_source'],'predicted_corner')
                self.assertEqual(c['edge_method'],'four_corners')
                self.assertEqual(c['length_rank'],0)
                self.assertEqual(c['world_polyline'].shape,(2,3))

    def test_incomplete_or_extra_corners_require_redetection(self):
        for count in [0,1,2,3,5,6]:
            geometry,k,camera=self.scene([[i,i] for i in range(count)])
            with self.assertRaisesRegex(ValueError,'exactly 4'):
                short_edge_targets(geometry,k,camera,0.,[0,0])

    def test_outer_boundary_fragment_or_curve_does_not_change_side_lengths(self):
        geometry,k,camera=self.scene()
        expected=short_edge_targets(geometry,k,camera,0.,[0,0])
        geometry['outer edge']=[[[0,0],[600,0],[600,400],[0,400],[0,0]]]
        actual=short_edge_targets(geometry,k,camera,0.,[0,0])
        for a,b in zip(expected,actual):
            self.assertEqual(a['length_m'],b['length_m'])
            np.testing.assert_allclose(a['world_edge'],b['world_edge'])

    def test_short_sides_use_metric_depth_not_image_length(self):
        pixels=np.array([[100,100],[220,100],[220,280],[100,280]],float)
        world=np.array([[0,0,0],[.5,0,0],[.5,.25,0],[0,.25,0]])
        def project(points):
            return np.array([world[np.linalg.norm(pixels-p,axis=1).argmin()] for p in points])
        candidates=short_edge_targets({'corner':pixels.tolist()},np.eye(3),np.eye(4),0.,[0,0],edge_projector=project)
        self.assertEqual(len(candidates),4)
        for c in candidates:
            self.assertAlmostEqual(c['length_m'],.25)
            self.assertAlmostEqual(abs(c['pixels'][1,0]-c['pixels'][0,0]),0.)

    def test_ambiguous_square_or_invalid_quad_is_rejected(self):
        for corners in [[[0,0],[100,0],[100,100],[0,100]],
                        [[0,0],[200,0],[20,20],[0,100]],
                        [[0,0],[0,0],[200,100],[0,100]]]:
            geometry,k,camera=self.scene(corners)
            with self.assertRaises(ValueError):short_edge_targets(geometry,k,camera,0.,[0,0])

    def test_short_side_normal_and_inset_reference_are_perpendicular_parallel(self):
        geometry,k,camera=self.scene()
        for c in short_edge_targets(geometry,k,camera,0.,[0,0]):
            p=c['pixels'];self.assertAlmostEqual((p[1]-p[0])@(p[2]-p[0]),0.)
            edge=c['world_edge'];tangent=edge[1]-edge[0]
            inward=np.cross([0,0,1],tangent);inward/=np.linalg.norm(inward)
            inset=inward_offset_segment(edge,inward,.03)
            np.testing.assert_allclose(inset-edge,np.tile(.03*inward,(2,1)),atol=1e-12)
            np.testing.assert_allclose(inset[1]-inset[0],tangent,atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(tangent),c['length_m'])


class CornerTwistTests(unittest.TestCase):
    def test_opposite_ends_mirror_for_all_four_rotated_edges(self):
        from fabric_short_edge import corner_tool_z_twist
        corners=np.array([[-.25,-.125,0],[.25,-.125,0],[.25,.125,0],[-.25,.125,0]])
        for yaw in [0.,.7,2.4]:
            r=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
            shifted=corners@r.T+np.array([.45,.03,.03])
            centre=shifted.mean(axis=0)
            for a,b in zip(shifted,np.roll(shifted,-1,axis=0)):
                edge=np.array([a,b]);inward=centre-edge.mean(axis=0);inward/=np.linalg.norm(inward)
                first=corner_tool_z_twist(edge,a,inward);second=corner_tool_z_twist(edge,b,inward)
                self.assertEqual(first,-second)
                self.assertEqual(abs(first),3.)
                self.assertEqual(first,corner_tool_z_twist(edge[::-1],a,inward))
                right=np.cross(inward,[0,0,1])
                self.assertEqual(first,3. if (a-edge.mean(axis=0))@right<0 else -3.)


class GraspOffsetTests(unittest.TestCase):
    def test_inward_and_along_offsets_mirror_at_each_corner(self):
        from fabric_short_edge import offset_grasp_target
        corners=np.array([[-.25,-.125,0],[.25,-.125,0],[.25,.125,0],[-.25,.125,0]])
        for yaw in [0.,.7,2.4]:
            r=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
            points=corners@r.T+np.array([.45,.03,.03])
            for a,b in zip(points,np.roll(points,-1,axis=0)):
                edge=np.array([a,b]);inward=points.mean(axis=0)-edge.mean(axis=0);inward/=np.linalg.norm(inward)
                for corner,opposite in [(a,b),(b,a)]:
                    target,along=offset_grasp_target(edge,corner,inward)
                    delta=target-corner
                    self.assertAlmostEqual(delta@inward,.003)
                    self.assertAlmostEqual(delta@along,.003)
                    self.assertGreater(along@(opposite-corner),0)
                    self.assertAlmostEqual(target[2],corner[2])
                    reverse,_=offset_grasp_target(edge[::-1],corner,inward)
                    np.testing.assert_allclose(target,reverse,atol=1e-12)
                    start=target-.023*inward
                    self.assertAlmostEqual((start-corner)@inward,-.02)
                    self.assertAlmostEqual((target-start)@along,0.)
