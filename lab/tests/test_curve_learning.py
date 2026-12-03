import importlib.util
from pathlib import Path
import unittest

import numpy as np


script = Path(__file__).resolve().parents[2] / 'studies/reward_design/car_racing/curve_learning/run_learning.py'
spec = importlib.util.spec_from_file_location('curve_learning_test_module', script)
learning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(learning)


class CurveRewardTest(unittest.TestCase):
    def test_fixed_distance_scale_and_initial_relocation_is_not_progress(self):
        env = learning.CurveEnvironment(start_fraction=.125, horizon=4)
        original = learning.probe.ProbeEnvironment(start_fraction=.125, horizon=4)
        try:
            np.testing.assert_array_equal(env.reset(), original.reset())
            self.assertEqual(env.progress, 0.)
            for _ in range(4):
                result = env.step([0., .5, .5])
                old = original.step([0., .5, .5])
                self.assertEqual(result.progress, old.progress)
                self.assertAlmostEqual(result.reward.objective, result.progress / 100.)
                self.assertAlmostEqual(result.reward.objective / old.reward.objective, env.track_length / 100.)
                self.assertEqual(result.reward.auxiliary, old.reward.auxiliary)
                self.assertEqual(result.reward.exclusion, old.reward.exclusion)
        finally:
            env.close()
            original.close()

    def test_stationary_policy_remains_permitted_at_curve_start(self):
        env = learning.CurveEnvironment(start_fraction=.875, horizon=16)
        try:
            env.reset()
            for _ in range(16):
                result = env.step([0., 0., 0.])
                self.assertFalse(result.terminated)
                self.assertEqual(result.reward.exclusion, 0.)
            self.assertTrue(result.truncated)
            self.assertLess(abs(env.progress), 1e-4)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
