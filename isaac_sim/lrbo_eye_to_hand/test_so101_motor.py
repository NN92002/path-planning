from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest

import numpy as np

from so101_admittance import AlongLineYield
from so101_force import RigidDynamics, VerticalForceEstimator
from so101_monitor import ExperimentWriter
from so101_motor import MotorObservation, VirtualServo, load_config


class MotorAndForceTests(unittest.TestCase):
    def setUp(self):
        self.params = load_config()
        self.q = np.array([.2, -1.1, .9, .8, -.3, .2])
        self.zero = np.zeros(6)

    def test_voltage_current_and_output_limits(self):
        model = VirtualServo(self.params)
        current, reported, voltage, load, effort = model.step(
            self.q, self.zero, self.zero, 1/240)
        np.testing.assert_allclose(current, voltage / self.params['resistance_ohm'], atol=1e-12)
        np.testing.assert_allclose(reported, np.round(abs(current) / .0065) * .0065)
        self.assertTrue(np.any(load < 0))
        self.assertLessEqual(max(abs(effort)), self.params['effort_limit_nm'])

    def test_inertial_matrix_is_symmetric_and_positive(self):
        plant = RigidDynamics(np.eye(3), 'fixed')
        mass = np.column_stack([plant.evaluate(self.q, self.zero, axis)[1] for axis in np.eye(6)])
        np.testing.assert_allclose(mass, mass.T, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(mass).min(), 0)

    def test_jaw_angle_only_moves_moving_jaw_jacobian(self):
        altered = self.q.copy()
        altered[-1] += .2
        for jaw in ('fixed', 'moving'):
            with self.subTest(jaw=jaw):
                plant = RigidDynamics(np.eye(3), jaw)
                original = plant.evaluate(self.q, self.zero, self.zero)[2]
                changed = plant.evaluate(altered, self.zero, self.zero)[2]
                self.assertEqual(np.allclose(original, changed), jaw == 'fixed')

    def test_vertical_estimate_from_bus_observations(self):
        plant = RigidDynamics(np.eye(3), 'fixed')
        estimate = VerticalForceEstimator(plant, self.params)
        gravity, _, jac = plant.evaluate(self.q, self.zero, self.zero)
        for force in (0., 4.):
            estimate.reset()
            required = gravity - jac[2] * force
            current = abs(required) / self.params['kt_output_nm_per_a']
            load = np.rint(np.sign(required) * current * self.params['resistance_ohm']
                           / self.params['supply_v'] * 1000)
            self.assertIsNone(estimate.sample(MotorObservation(0., self.q, self.q, self.zero, current, load)))
            result = estimate.sample(MotorObservation(.02, self.q, self.q, self.zero, current, load))
            self.assertAlmostEqual(result['fz_n'], force, delta=.04)
            self.assertTrue(np.isnan(result['fx_n']))

    def test_vertical_estimate_with_horizontal_contact_force(self):
        plant = RigidDynamics(np.eye(3), 'fixed')
        estimate = VerticalForceEstimator(plant, self.params | {'separate_horizontal_force': True})
        gravity, _, jac = plant.evaluate(self.q, self.zero, self.zero)
        force = np.array([2., -3., 1.])
        signed_current = (gravity - jac.T @ force) / self.params['kt_output_nm_per_a']
        estimate.sample(MotorObservation(0., self.q, self.q, self.zero, self.zero, self.zero))
        result = estimate.sample(MotorObservation(.02, self.q, self.q, self.zero, self.zero, self.zero),
                                 signed_current=signed_current)
        np.testing.assert_allclose([result['fx_n'], result['fy_n'], result['fz_n']], force, atol=.04)

    def test_ur5e_admittance_projects_force_and_retreats_on_line(self):
        axis = AlongLineYield([0., 0.], [.06, .08], 3.)
        tangent = np.array([.6, .8])
        normal = np.array([-.8, .6])
        self.assertFalse(axis.step(5 * normal, .040, .039, .02, 1.))
        self.assertAlmostEqual(axis.measured, 0.)
        self.assertFalse(axis.step(-tangent, .032, .040, .02, 1.02))
        self.assertTrue(axis.step(-tangent, .029, .027, .02, 1.04))
        self.assertLess(axis.measured, 0.)
        self.assertLess(axis.virtual, 0.)
        for i in range(100):
            axis.step(-tangent, .029, .027, .02, 1.06 + i * .02)
        self.assertAlmostEqual(axis.offset, -.004)
        axis.limit_retreat(.001)
        self.assertAlmostEqual(axis.offset, -.001)
        self.assertAlmostEqual((axis.offset * axis.tangent) @ normal, 0.)

    def test_physical_yield_waits_for_contact_and_retracts_monotonically(self):
        controller = AlongLineYield([0., 0.], [1., 0.], 3., physical=True)
        motor = np.array([-.9, .3])
        self.assertFalse(controller.step_contact(motor, np.zeros(2), 0., .02, 0.))
        self.assertTrue(controller.step_contact(motor, np.array([-.5, .2]), .6, .02, .02))
        offset = controller.offset
        for i in range(1, 60):
            self.assertTrue(controller.step_contact(motor, np.zeros(2), 0., .02, .02 + i*.02))
            self.assertLessEqual(controller.offset, offset)
            offset = controller.offset
        self.assertLess(offset, 0.)
        self.assertEqual(controller.last_hit, .02)

    def test_csv_truth_is_separate_and_summary_uses_valid_pairs(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / 'experiment'
            writer = ExperimentWriter(target, {})
            writer.push({'simulation_s': 1., 'fz_n': 3.}, {'simulation_s': 1., 'fz_error_n': -2.})
            writer.push({'simulation_s': 2., 'fz_n': float('nan')}, {'simulation_s': 2., 'fz_error_n': float('nan')})
            writer.closed.set()
            writer.thread.join(3)
            self.assertFalse(writer.thread.is_alive())
            with (target / 'motor_observations.csv').open() as file:
                self.assertNotIn('fz_error_n', next(csv.DictReader(file)))
            summary = json.loads((target / 'summary.json').read_text())
            self.assertEqual(summary['matched_fz_samples'], 1)
            self.assertEqual(summary['full_recording_rmse_n'], 2.)


if __name__ == '__main__':
    unittest.main()
