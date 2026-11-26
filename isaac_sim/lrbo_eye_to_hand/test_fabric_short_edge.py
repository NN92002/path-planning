import unittest
import numpy as np
from fabric_short_edge import short_edge_targets, inward_offset_segment,boundary_edges

class ShortSideTests(unittest.TestCase):
    def scene(self,corners):
        pixels=np.array([[195,178],[445,178],[445,303],[195,303]],float)
        geometry={'corner':corners,'outer edge':[np.linspace(a,b,100).tolist() for a,b in zip(pixels,np.roll(pixels,-1,axis=0))]}
        k=np.array([[500.,0,320],[0,500,240],[0,0,1]])
        camera=np.diag([1.,-1.,-1.,1.]);camera[2,3]=1.
        return geometry,k,camera

    def test_any_number_of_corners_uses_observed_edges(self):
        corners=[[195,178],[445,178],[445,303],[195,303],[320,240],[200,180]]
        for count in [0,1,2,3,4,5,6]:
            with self.subTest(count=count):
                geometry,k,camera=self.scene(corners[:count])
                targets=short_edge_targets(geometry,k,camera,0.,[0,0])
                self.assertTrue(targets)
                for t in targets:
                    if t['length_rank']==0:self.assertAlmostEqual(t['length_m'],.25)
                if count==0:self.assertTrue(all(t['target_source']=='edge_endpoint' for t in targets))

    def test_single_edge_can_use_inner_edge_to_establish_interior(self):
        geometry,k,camera=self.scene([])
        geometry.update(corner=[[100,100]],**{'outer edge':[[[100,100],[200,100]]],
                                             'inner edge':[[[120,120],[180,120]]]})
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        self.assertEqual(len(targets),1)
        self.assertAlmostEqual(targets[0]['length_m'],.2)
        self.assertGreater(targets[0]['pixels'][2,1],targets[0]['pixels'][0,1])

    def test_length_follows_curved_boundary_not_corner_chord(self):
        geometry,k,camera=self.scene([[195,178],[445,178],[445,303],[195,303]])
        y=np.linspace(178,303,100);x=195+15*np.sin(np.linspace(0,np.pi,100))
        geometry['outer edge'][3]=np.c_[x,y].tolist()
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        curved=[t for t in targets if t['length_rank']==0 and t['length_m']>.251]
        self.assertTrue(curved)
        for t in curved:
            self.assertGreater(t['length_m'],np.linalg.norm(t['world_edge'][1]-t['world_edge'][0]))
            self.assertGreater(len(t['world_polyline']),2)

    def test_closed_boundary_with_no_predicted_corners(self):
        pixels=np.array([[195,178],[445,178],[445,303],[195,303],[195,178]],float)
        geometry,k,camera=self.scene([])
        geometry['outer edge']=[pixels.tolist()]
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        self.assertEqual(len(targets),4)
        self.assertTrue(all(t['length_rank']==0 for t in targets))
        self.assertTrue(all(abs(t['length_m']-.25)<1e-9 for t in targets if t['length_rank']==0))

    def test_collinear_fragments_are_measured_as_one_edge(self):
        geometry,k,camera=self.scene([])
        geometry['outer edge'][1]=[[445,178],[445,230]]
        geometry['outer edge'].append([[445,230],[445,303]])
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        self.assertTrue(all(abs(t['length_m']-.25)<1e-9 for t in targets if t['length_rank']==0))

    def test_metric_short_side_normal(self):
        pixels=np.array([[195,178],[445,178],[445,303],[195,303]],float)
        geometry={'corner':pixels.tolist(),'outer edge':[np.linspace(a,b,100).tolist() for a,b in zip(pixels,np.roll(pixels,-1,axis=0))]}
        k=np.array([[500.,0,320],[0,500,240],[0,0,1]])
        camera=np.diag([1.,-1.,-1.,1.]);camera[2,3]=1.
        targets=short_edge_targets(geometry,k,camera,0.,[0,0])
        self.assertEqual(len(targets),4)
        for target in targets:
            if target['length_rank']!=0:continue
            self.assertAlmostEqual(target['length_m'],.25)
            p=target['pixels'];edge=p[1]-p[0];normal=p[2]-p[0]
            self.assertAlmostEqual(edge@normal,0.)
            self.assertAlmostEqual(edge[0],0.)

    def test_inward_offset_is_metric_parallel(self):
        edge=np.array([[.2,.1,.03],[.35,.3,.03]])
        tangent=edge[1]-edge[0]
        inward=np.cross([0,0,1],tangent);inward/=np.linalg.norm(inward)
        inset=inward_offset_segment(edge,inward,.03)
        np.testing.assert_allclose(inset-edge,np.tile(.03*inward,(2,1)),atol=1e-12)
        np.testing.assert_allclose(inset[1]-inset[0],tangent,atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(inset[0]-edge[0]),.03)

    def test_rounded_contour_seam_does_not_hide_a_side(self):
        outline=[[87,236],[107,199],[132,138],[141,107],[145,104],[184,114],[354,134],
                 [412,143],[478,147],[480,151],[469,297],[386,290],[151,254],[87,239],[87,236]]
        geometry={'corner':[],'outer edge':[outline]}
        self.assertEqual(len(boundary_edges(geometry)),4)
        geometry,k,camera=self.scene([]);geometry['outer edge']=[outline]
        self.assertEqual(len(short_edge_targets(geometry,k,camera,0.,[0,0])),4)

    def test_reference_fit_uses_edge_interior_despite_endpoint_noise(self):
        from fabric_short_edge import fit_boundary_line
        y=np.linspace(0,.25,101);x=np.zeros_like(y);x[0]=.01;x[-1]=-.01
        edge,rms=fit_boundary_line(np.c_[x,y,np.full_like(y,.03)])
        tangent=edge[1]-edge[0];tangent/=np.linalg.norm(tangent)
        self.assertGreater(abs(tangent[1]),np.cos(np.radians(.5)))
        inward=np.array([1.,0.,0.]);inset=inward_offset_segment(edge,inward,.03)
        np.testing.assert_allclose(inset[1]-inset[0],edge[1]-edge[0],atol=1e-12)
        self.assertGreater(rms,0.)

    def test_missing_boundary_rejected(self):
        with self.assertRaises(ValueError):short_edge_targets({'corner':[[1,1]],'outer edge':[]},np.eye(3),np.eye(4),0,[0,0])

if __name__=='__main__':unittest.main()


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
