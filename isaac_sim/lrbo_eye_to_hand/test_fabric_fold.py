import unittest
from pathlib import Path
import numpy as np
from edge_tip_path import URDFModel,tool_orientation,transform_points
from paper_slide import contact_at_target
from fabric_fold import append_inward_fold, mirror_point_across_edge, append_mirror_fold, append_axis_aimed_fold
from test_paper_slide import RATIOS

class FoldTests(unittest.TestCase):
    def test_inset_axis_mirrors_original_point_60mm_inward(self):
        point=np.array([.3,0.,.03])
        edge=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        np.testing.assert_allclose(mirror_point_across_edge(point,edge),[.3,.06,.03],atol=1e-12)
        mirrored=mirror_point_across_edge(point,edge)
        np.testing.assert_allclose(mirror_point_across_edge(mirrored,edge),point,atol=1e-12)

    def test_mirror_arc_keeps_original_45_degree_orientation(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_mirror_fold(plan,model,RATIOS,tool_turn_deg=0.)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.06,.03],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][90],[.3,.03,.06],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        for r in plan['fold_rotations']:np.testing.assert_allclose(r,rotation,atol=1e-10)
        radius=np.linalg.norm(plan['fold_tip']-np.array([.3,.03,.03]),axis=1)
        np.testing.assert_allclose(radius,.03,atol=1e-10)

    def test_close_then_upright_and_vertical_mirror_transfer(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_mirror_fold(plan,model,RATIOS,tool_turn_deg=0.,upright_before_transfer=True)
        np.testing.assert_allclose(plan['upright_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['upright_tcp'][-1],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.06,.03],atol=1e-10)
        for r in plan['fold_rotations']:np.testing.assert_allclose(r[:,2],[0,0,-1],atol=1e-10)
        values={name:.7*ratio for name,ratio in RATIOS.items()}
        inverse=np.linalg.inv(model.pose('tool0',values))
        for tcp,r in zip(np.r_[plan['upright_tcp'],plan['fold_tcp']],np.r_[plan['upright_rotations'],plan['fold_rotations']]):
            for name,vertices in model._paper_geometry:
                if 'finger' in name or 'knuckle' in name or 'robotiq_140_base' in name:
                    points=transform_points(inverse@model.pose(name,values),vertices)@r.T+tcp
                    self.assertGreaterEqual(points[:,2].min(),.03-1e-8,name)

    def test_arc_aim_then_rigid_rotation_stops_before_table(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_axis_aimed_fold(plan,model,RATIOS)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        i=plan['axis_alignment_index'];pivot=np.array([.3,.03,.03])
        toward=pivot-plan['fold_tcp'][i]
        toward[0]=0; toward/=np.linalg.norm(toward)
        np.testing.assert_allclose(plan['fold_rotations'][i,:,2],toward,atol=1e-9)
        self.assertGreater(plan['axis_alignment_deg'],0.)
        self.assertLess(plan['axis_alignment_deg'],90.)
        self.assertTrue(plan['stopped_before_mirror'])
        self.assertLess(plan['fold_angle_deg'],180)
        values={name:.7*ratio for name,ratio in RATIOS.items()}
        inverse=np.linalg.inv(model.pose('tool0',values))
        geometry=[transform_points(inverse@model.pose(n,values),v) for n,v in model.collision_vertices() if n.startswith('robotiq_')]
        minimum=[]
        for j,(tcp,r) in enumerate(zip(plan['fold_tcp'],plan['fold_rotations'])):
            np.testing.assert_allclose(tcp+r@plan['fold_offset'],plan['fold_tip'][j],atol=1e-10)
            if j>=i:
                turn=r@rotation.T
                np.testing.assert_allclose(tcp,pivot+turn@(plan['fold_tcp'][i]-pivot),atol=1e-10)
                minimum.append(min((v@r.T+tcp)[:,2].min() for v in geometry)-.03)
        self.assertGreaterEqual(min(minimum),.003-1e-10)
        self.assertAlmostEqual(minimum[-1],.003,places=8)
        np.testing.assert_allclose(plan['mirror_reference'],[.3,.06,.03],atol=1e-10)
        self.assertNotIn('mirror_target',plan)

    def test_other_side_hold_crosses_axis_without_mirror_placement(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,35,toward=[0,1,0])
        self.assertAlmostEqual(np.degrees(np.arcsin(abs((rotation@axis)[2]))),35.)
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_axis_aimed_fold(plan,model,RATIOS,clearance_m=.008,stop_angle_deg=120.)
        self.assertTrue(plan['other_side_hold'])
        self.assertAlmostEqual(plan['fold_angle_deg'],120.)
        self.assertGreater(plan['fold_tip'][-1,1],.03)
        self.assertGreater(plan['fold_tip'][-1,2],.05)
        self.assertTrue(np.all(plan['fold_angles_rad']<=np.radians(120.)+1e-10))
        self.assertNotIn('mirror_target',plan)
        self.assertNotIn('mirror_reference',plan)

    def test_local_z_twist_is_progressive_and_preserves_tcp_orbit_and_aim(self):
        from edge_tip_path import rotation_axis_angle
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,35,toward=[0,1,0])
        def build(twist):
            plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
            plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
            return append_axis_aimed_fold(plan,model,RATIOS,clearance_m=.008,stop_angle_deg=120.,tool_z_twist_deg=twist)
        baseline=build(0.);twisted=build(3.);negative=build(-3.)
        self.assertAlmostEqual(negative['fold_tool_z_twist_deg'][-1],-3.)
        np.testing.assert_allclose(negative['fold_tcp'],baseline['fold_tcp'],atol=1e-10)
        np.testing.assert_allclose(baseline['fold_rotations'][-1].T@negative['fold_rotations'][-1],
                                   rotation_axis_angle([0,0,1],np.radians(-3.)),atol=1e-10)
        np.testing.assert_allclose(twisted['fold_tcp'],baseline['fold_tcp'],atol=1e-10)
        np.testing.assert_allclose(twisted['fold_rotations'][:,:,2],baseline['fold_rotations'][:,:,2],atol=1e-10)
        i=twisted['axis_alignment_index']
        np.testing.assert_allclose(twisted['fold_tool_z_twist_deg'][:i+1],0.,atol=1e-12)
        self.assertTrue(np.all(np.diff(twisted['fold_tool_z_twist_deg'])>=-1e-12))
        self.assertAlmostEqual(twisted['fold_tool_z_twist_deg'][-1],3.)
        np.testing.assert_allclose(baseline['fold_rotations'][-1].T@twisted['fold_rotations'][-1],
                                   rotation_axis_angle([0,0,1],np.radians(3.)),atol=1e-10)
        np.testing.assert_allclose(twisted['fold_tip'],twisted['fold_tcp']+twisted['fold_rotations']@twisted['fold_offset'],atol=1e-10)
        values={name:.7*ratio for name,ratio in RATIOS.items()};inverse=np.linalg.inv(model.pose('tool0',values))
        for tcp,r in zip(np.r_[twisted['fold_tcp'][i:],negative['fold_tcp'][i:]],np.r_[twisted['fold_rotations'][i:],negative['fold_rotations'][i:]]):
            for name,vertices in model.collision_vertices():
                if name.startswith('robotiq_'):
                    points=transform_points(inverse@model.pose(name,values),vertices)@r.T+tcp
                    self.assertGreaterEqual(points[:,2].min()-.03,.008-1e-9)

    def test_complete_vertical_lift_before_aiming_and_orbit(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,35,toward=[0,1,0])
        values={name:.7*ratio for name,ratio in RATIOS.items()};inverse=np.linalg.inv(model.pose('tool0',values))
        geometry=[transform_points(inverse@model.pose(n,values),v) for n,v in model.collision_vertices() if n.startswith('robotiq_')]
        for twist in [3.,-3.]:
            plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
            plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
            append_axis_aimed_fold(plan,model,RATIOS,clearance_m=.0062,stop_angle_deg=120.,tool_z_twist_deg=twist,lift_height_m=.02)
            lift_end=plan['lift_end_index'];aim_end=plan['axis_alignment_index']
            np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
            delta=plan['fold_tcp'][:lift_end+1]-plan['fold_tcp'][0]
            np.testing.assert_allclose(delta[:,:2],0.,atol=1e-10)
            self.assertAlmostEqual(delta[-1,2],.02)
            self.assertTrue(np.all(np.diff(delta[:,2])>0))
            for r in plan['fold_rotations'][:lift_end+1]:np.testing.assert_allclose(r,rotation,atol=1e-10)
            for p in plan['fold_tcp'][lift_end:aim_end+1]:np.testing.assert_allclose(p,plan['fold_tcp'][lift_end],atol=1e-10)
            np.testing.assert_allclose(plan['fold_tool_z_twist_deg'][:aim_end+1],0.,atol=1e-12)
            self.assertGreater(plan['fold_angle_deg'],90.)
            self.assertLessEqual(plan['fold_angle_deg'],120.)
            self.assertEqual(np.sign(plan['fold_tool_z_twist_deg'][-1]),np.sign(twist))
            np.testing.assert_allclose(plan['fold_axis'][:,2],.03,atol=1e-12)
            fold_axis=plan['fold_axis'][1]-plan['fold_axis'][0];fold_axis/=np.linalg.norm(fold_axis)
            for p,r in zip(plan['fold_tcp'][lift_end:],plan['fold_rotations'][lift_end:]):
                self.assertGreaterEqual(min((v@r.T+p)[:,2].min() for v in geometry)-.03,.0062-1e-9)
            for p,r in zip(plan['fold_tcp'][aim_end:],plan['fold_rotations'][aim_end:]):
                toward=plan['fold_axis'][0]-p;toward-=fold_axis*(toward@fold_axis);toward/=np.linalg.norm(toward)
                np.testing.assert_allclose(r[:,2],toward,atol=1e-9)

    def test_rigid_fold_about_inset_axis(self):
        model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
        _,axis,roll,_=model.closed_tip(RATIOS)
        rotation,_,_=tool_orientation([1,0,0],[0,0,1],axis,roll,45,toward=[0,1,0])
        plan=contact_at_target(model,RATIOS,np.array([.3,0,.03]),rotation,np.array([0,1,0]),.03)
        plan['inset_edge_world']=np.array([[.3,.03,.0305],[.55,.03,.0305]])
        append_inward_fold(plan,model,RATIOS,90)
        np.testing.assert_allclose(plan['fold_tcp'][0],plan['closure'][-1][0],atol=1e-10)
        np.testing.assert_allclose(plan['fold_tip'][:,0],.3)
        radius=np.linalg.norm(plan['fold_tip'][:,1:]-np.array([.03,.0305]),axis=1)
        np.testing.assert_allclose(radius,radius[0],atol=1e-10)
        self.assertGreater(plan['fold_tip'][-1,1],plan['corner'][1])
        self.assertGreater(plan['fold_tip'][-1,2],plan['corner'][2])
        self.assertEqual(len(plan['fold_tip']),91)
        relative=plan['fold_rotations'][-1]@plan['rotation'].T
        self.assertAlmostEqual(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)),np.pi/2)
        np.testing.assert_allclose(plan['fold_tip'][-1],[.3,.0295,.0605],atol=1e-8)
        for tcp,r in zip(plan['fold_tcp'],plan['fold_rotations']):
            values={name:.7*ratio for name,ratio in RATIOS.items()}
            inverse=np.linalg.inv(model.pose('tool0',values))
            for name,vertices in model._paper_geometry:
                if 'finger' in name or 'knuckle' in name or 'robotiq_140_base' in name:
                    points=transform_points(inverse@model.pose(name,values),vertices)@r.T+tcp
                    self.assertGreaterEqual(points[:,2].min(),.03-1e-8,name)

if __name__=='__main__':unittest.main()
