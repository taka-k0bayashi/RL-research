import unittest

import numpy as np

from rl_lab.algorithms.risky_progress_exact import CoupledPolicy, directions, project
from rl_lab.envs.risky_progress import IndependentPolicy


class ExactLearningTests(unittest.TestCase):
    def test_true_gradients_against_finite_differences(self):
        for k, freeze in [(0, False), (1, False), (3, False), (3, True)]:
            a, b = .7, 0. if freeze else -.4
            stats = CoupledPolicy(a, b, k, freeze).statistics()
            for metric, key, sign in [('objective', 'objective_gradient', 1),
                                      ('failure_rate', 'exclusion_gradient', -1)]:
                numeric = np.zeros(2)
                for j in range(1 if freeze else 2):
                    plus = np.array([a, b]); minus = plus.copy()
                    plus[j] += 1e-5; minus[j] -= 1e-5
                    numeric[j] = sign * (CoupledPolicy(*plus, k, freeze).statistics()[metric]
                                        - CoupledPolicy(*minus, k, freeze).statistics()[metric]) / 2e-5
                np.testing.assert_allclose(stats[key], numeric, atol=1e-10)

    def test_parameterization_and_conditional_formula(self):
        for k in (0, 1, 3):
            stats = CoupledPolicy(.8, .6 + k * .8, k).statistics()
            base = IndependentPolicy(.8, .6)
            self.assertAlmostEqual(stats['objective'], base.evaluate()['progress'])
            self.assertAlmostEqual(stats['failure_rate'], base.evaluate()['failure_rate'])
            c = base.exact_gradients()['failure_conditional'][1]
            np.testing.assert_allclose(stats['conditional_gradient'], [-k*c, c], atol=1e-15)
            self.assertAlmostEqual(stats['failure_rate'], stats['objective']*(1-stats['skill']))

    def test_projection_and_de_equality(self):
        for freeze in (False, True):
            for k in (0, 1, 3):
                stats = CoupledPolicy(.8, 0., k, freeze).statistics()
                updates, zero = directions(stats)
                self.assertFalse(zero)
                np.testing.assert_allclose(updates['D'], updates['E'], atol=1e-14)
                self.assertGreaterEqual(stats['objective_gradient'] @ project(
                    stats['objective_gradient'], stats['exclusion_gradient'])[0], -1e-15)
                if freeze:
                    self.assertTrue(all(x[1] == 0. for x in updates.values()))
        value, zero = project(np.zeros(2), np.array([-2., 1.]))
        self.assertTrue(zero)
        np.testing.assert_array_equal(value, [-2., 1.])


if __name__ == '__main__':
    unittest.main()
