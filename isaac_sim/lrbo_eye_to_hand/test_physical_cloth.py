import unittest
import numpy as np
from physical_cloth import SettlingWindow


class SettlingTests(unittest.TestCase):
    def test_contact_jitter_settles_even_with_large_instantaneous_velocity(self):
        window=SettlingWindow()
        for i in range(61):
            points=np.zeros((8,3));points[:,2]=.0002*(-1)**i
            ready,_,_=window.update(i/60,points,[0,2,4,6])
            if i<30:self.assertFalse(ready)
        self.assertTrue(ready)

    def test_continuous_drift_does_not_settle(self):
        window=SettlingWindow()
        for i in range(61):
            points=np.zeros((8,3));points[:,0]=i/60*.01
            ready,_,_=window.update(i/60,points,[0,2,4,6])
            self.assertFalse(ready)

    def test_one_moving_corner_blocks_readiness(self):
        window=SettlingWindow()
        for i in range(61):
            points=np.zeros((1000,3));points[0,2]=.002*np.sin(i/60*2*np.pi)
            ready,_,_=window.update(i/60,points,[0,2,4,6])
        self.assertFalse(ready)

    def test_simulation_reset_requires_new_window(self):
        window=SettlingWindow();points=np.zeros((8,3))
        for i in range(61):window.update(i/60,points,[0])
        self.assertFalse(window.update(0,points,[0])[0])


class SolidClearanceTests(unittest.TestCase):
    def test_open_table_gap_is_not_solid_penetration(self):
        from physical_cloth import solid_underside_clearance
        class Surface:
            def height_xy(self,xy,bridge_gap=False):
                assert not bridge_gap
                return np.where(abs(xy[:,0])<.1,np.nan,0.)
        points=np.array([[-1,0,.0007],[0,0,-.01],[1,0,.0007]])
        self.assertAlmostEqual(solid_underside_clearance(Surface(),points,.0002),.0006)

    def test_underside_accounts_for_physical_thickness(self):
        from physical_cloth import solid_underside_clearance
        class Surface:
            def height_xy(self,xy,bridge_gap=False):return np.zeros(len(xy))
        self.assertAlmostEqual(solid_underside_clearance(Surface(),np.array([[0,0,.00005]]),.0002),-.00005)

    def test_face_can_penetrate_when_all_vertices_clear(self):
        from physical_cloth import solid_underside_clearance
        class Surface:
            def height_xy(self,xy,bridge_gap=False):
                return (np.linalg.norm(xy-np.array([1/3,1/3]),axis=1)<.02).astype(float)
        points=np.array([[0,0,.5],[1,0,.5],[0,1,.5]])
        self.assertGreater(solid_underside_clearance(Surface(),points,.0002),0)
        self.assertLess(solid_underside_clearance(Surface(),points,.0002,np.array([[0,1,2]])),0)
