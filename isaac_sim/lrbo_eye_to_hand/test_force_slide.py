import unittest
import numpy as np
from force_slide import ForceSlide,world_wrist_force

class ForceTests(unittest.TestCase):
    def control(self):return ForceSlide(np.array([0.,0.,.03]),np.array([.02,0.,.03]),.05,.03)
    def test_xy_requires_sustained_threshold(self):
        c=self.control()
        for _ in range(20):p,_=c.update(0.,.01)
        self.assertEqual(c.distance,0.)
        for _ in range(5):c.update(8.,.01)
        self.assertEqual(c.distance,0.)
        for _ in range(30):c.update(1.5,.01)
        self.assertEqual(c.state,'slide');self.assertGreater(c.distance,0.)
    def test_admittance_sign_contact_loss_and_limits(self):
        c=self.control();c.state='slide';c.filtered=8.
        z=c.z;c.update(8.,.01);self.assertGreater(c.z,z)
        c.filtered=.8;z=c.z;c.update(.8,.01);self.assertLess(c.z,z)
        with self.assertRaises(ValueError):c.update(21.,.01)
        with self.assertRaises(ValueError):c.update(float('nan'),.01)
        with self.assertRaises(ValueError):c.update(0.,.2)
    def test_horizontal_motion_requires_one_to_two_newtons(self):
        c=self.control();c.state='slide';c.filtered=1.5
        c.update(1.5,.01);self.assertGreater(c.distance,0.)
        distance=c.distance
        c.filtered=2.3;z=c.z;c.update(2.3,.01)
        self.assertEqual(c.distance,distance);self.assertGreater(c.z,z)
        c.filtered=.8;z=c.z;c.update(.8,.01)
        self.assertEqual(c.distance,distance);self.assertLess(c.z,z)

    def test_slide_finishes_open_for_original_closure(self):
        c=self.control()
        for _ in range(900):p,a=c.update(1.5,.01)
        self.assertEqual(c.state,'done');self.assertAlmostEqual(a,0.)
        np.testing.assert_allclose(p[:2],[.02,0])
    def test_lost_contact_freezes_horizontal_motion(self):
        c=self.control();c.state='slide'
        with self.assertRaisesRegex(ValueError,'Lost tabletop contact'):
            for _ in range(510):c.update(0.,.01)
        self.assertEqual(c.distance,0.)

    def test_lower_surface_recovery_descends_without_horizontal_motion(self):
        c=self.control();c.state='slide';c.filtered=0.
        initial_z=c.z
        for _ in range(250):c.update(0.,.01)
        self.assertEqual(c.distance,0.)
        self.assertLess(c.z,initial_z-.007)
        for _ in range(60):c.update(1.5,.01)
        self.assertGreater(c.distance,0.)
        self.assertEqual(c.lost,0.)

    def test_wrist_rotation_and_invalid_data(self):
        r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(world_wrist_force([1,2,3,0,0,0],r,np.eye(3)),[-2,1,3])
        with self.assertRaises(ValueError):world_wrist_force([np.nan]*6,r,r)

if __name__=='__main__':unittest.main()
