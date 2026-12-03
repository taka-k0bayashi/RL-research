"""Physical reset invariants for the separate research diagnostic environment."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from rl_lab.envs.car_racing_state import CarRacingStateEnvironment


path = Path(__file__).resolve().parents[2] / 'studies/reward_design/car_racing/diagnostics/run_audit.py'
spec = importlib.util.spec_from_file_location('car_racing_diagnostic_audit', path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class PhysicalResetTest(unittest.TestCase):
    def test_default_reset_preserves_original_transition(self):
        original = CarRacingStateEnvironment(horizon=4)
        probe = audit.ProbeEnvironment(horizon=4)
        try:
            np.testing.assert_array_equal(original.reset(), probe.reset())
            for _ in range(4):
                a = original.step([0., .5, .5])
                b = probe.step([0., .5, .5])
                np.testing.assert_array_equal(a.observation, b.observation)
                self.assertEqual(a.reward, b.reward)
        finally:
            original.close()
            probe.close()

    def test_angled_start_resets_all_bodies_and_has_no_artificial_progress(self):
        env = audit.ProbeEnvironment(start_fraction=.375, initial_speed=5.)
        try:
            observation = env.reset()
            self.assertEqual(env.progress, 0.)
            self.assertEqual(env.steps, 0)
            bodies = env.environment.world.bodyCount
            hull = env.environment.car.hull
            self.assertAlmostEqual(np.linalg.norm(hull.linearVelocity), 5., places=5)
            for wheel in env.environment.car.wheels:
                self.assertLess(np.linalg.norm(np.array(wheel.joint.anchorA) - wheel.joint.anchorB), 1e-4)
                self.assertAlmostEqual(wheel.omega * wheel.wheel_rad, 5.)
                self.assertAlmostEqual(wheel.angle, hull.angle)
            np.testing.assert_array_equal(env.reset(), observation)
            self.assertEqual(env.environment.world.bodyCount, bodies)
            result = env.step([0., 0., 0.])
            self.assertGreater(result.progress, .08)
            self.assertLess(result.progress, .12)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
