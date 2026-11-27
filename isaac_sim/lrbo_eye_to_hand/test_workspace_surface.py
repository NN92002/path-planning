import unittest
from pathlib import Path
import numpy as np
from workspace_surface import WorkspaceSurface,pixels_on_surface,fit_contact_plan
from edge_tip_path import URDFModel,tool_orientation,transform_points
from paper_slide import contact_at_target
from test_paper_slide import RATIOS

class SurfaceTests(unittest.TestCase):
    def test_reference_coordinates_seed_gap_and_bounds(self):
        a=WorkspaceSurface(1001);b=WorkspaceSurface(1001)
        self.assertEqual(a.source,b.source)
        self.assertAlmostEqual(a.source.gap,.00030629746428497548)
        self.assertAlmostEqual(a.source.step,-.0002905797193078011)
        xy=np.array([[.72,-.15],[.7,.2]])
        x,y=a.reference_xy(xy)
        expected=[.03+a.source.boards[i].height(x[j],y[j]) for j,i in enumerate([0,1])]
        np.testing.assert_allclose(a.height_xy(xy),expected)
        self.assertTrue(np.isnan(a.height_xy([[.45,0.]])[0]))
        self.assertTrue(np.isfinite(a.height_xy([[.45,0.]],bridge_gap=True)[0]))
        self.assertTrue(np.isnan(a.height_xy([[2.,2.]])[0]))
        self.assertEqual((a.source.stiffness,a.source.damping),(18000.,120.))
    def test_collision_broad_phase_height_bound_is_conservative(self):
        for seed in range(10):
            surface=WorkspaceSurface(seed)
            x,y=np.meshgrid(np.linspace(-.24,1.14,80),np.linspace(-.49,.49,80))
            heights=surface.height_xy(np.c_[x.ravel(),y.ravel()])
            self.assertLessEqual(np.nanmax(heights),surface.upper_height+1e-12)

    def test_clearance_follows_local_height_instead_of_flat_plane(self):
        surface=WorkspaceSurface(1002,nominal_z=.02)
        xy=np.array([[.72,-.15],[.7,.2]])
        points=np.c_[xy,surface.height_xy(xy)+.0002]
        self.assertAlmostEqual(surface.clearance(points),.0002)
        self.assertLess(points[:,2].min()-.03,-.005)
    def test_camera_rays_hit_warped_visual_surface(self):
        surface=WorkspaceSurface(1002)
        camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[:3,3]=[.45,0.,.5]
        intrinsics=np.array([[300.,0,320.],[0,300.,240.],[0,0,1.]])
        pixels=np.array([[320.,240.],[330.,245.]])
        points=pixels_on_surface(pixels,intrinsics,camera,surface)
        np.testing.assert_allclose(points[:,2],surface.height_xy(points[:,:2],bridge_gap=True)+.0005,atol=1e-8)
        local=(points-camera[:3,3])@camera[:3,:3]
        projected=local@intrinsics.T
        np.testing.assert_allclose(projected[:,:2]/projected[:,2,None],pixels,atol=1e-8)
    def test_closure_footprints_are_fitted_to_actual_terrain(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([0,1,0],[0,0,1],axis,roll,45,toward=[-1,0,0])
        plan=contact_at_target(model,RATIOS,np.array([.71,-.15,.03]),rotation,np.array([-1,0,0]),.03,outside_distance=.02)
        surface=WorkspaceSurface(1002)
        fit_contact_plan(plan,model,RATIOS,surface)
        geometry=model.collision_vertices()
        for tcp,angle in [plan['closure'][i] for i in [0,35,70]]:
            values={k:angle*v for k,v in RATIOS.items()};inverse=np.linalg.inv(model.pose('tool0',values))
            minimum=min(surface.clearance(transform_points(inverse@model.pose(n,values),v)@rotation.T+tcp)
                        for n,v in geometry if n.startswith('robotiq_'))
            self.assertAlmostEqual(minimum,0.,places=8)

if __name__=='__main__':unittest.main()
