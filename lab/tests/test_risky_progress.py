import unittest

import numpy as np

from rl_lab.envs.risky_progress import IndependentPolicy, failure_probability, loo, sampled_gradients


class RiskyProgressTest(unittest.TestCase):
    def test_proposed_deterministic_slopes_and_bounds(self):
        self.assertAlmostEqual(1 - 5 * float(failure_probability(1, 0)), -.325)
        self.assertAlmostEqual(1 - 5 * float(failure_probability(1, 1)), .9)
        self.assertEqual(float(failure_probability(0, -1)), 0.)
        for v, u in ((-1, 0), (1, 2), (np.nan, 0)):
            with self.assertRaises(ValueError):
                failure_probability(v, u)

    def test_exact_score_gradient_agrees_with_finite_difference(self):
        theta = np.array([.3, -.2])
        policy = IndependentPolicy(*theta)
        v, u, _, weights = policy.enumerate()
        self.assertAlmostEqual(weights.sum(), 1.)
        np.testing.assert_allclose(weights @ policy.scores(v, u), 0., atol=1e-15)
        gradient = policy.exact_gradients()['total_raw']
        eps = 1e-5
        finite = []
        for axis in np.eye(2):
            plus = IndependentPolicy(*(theta + eps * axis)).evaluate()['expected_reward']
            minus = IndependentPolicy(*(theta - eps * axis)).evaluate()['expected_reward']
            finite.append((plus - minus) / (2 * eps))
        np.testing.assert_allclose(gradient, finite, atol=1e-10)

    def test_conditional_correction_removes_speed_penalty_only(self):
        gradients = IndependentPolicy().exact_gradients()
        self.assertLess(gradients['total_raw'][0], 0)
        self.assertGreater(gradients['total_conditional'][0], 0)
        self.assertAlmostEqual(gradients['failure_conditional'][0], 0.)
        self.assertAlmostEqual(gradients['failure_conditional'][1], gradients['failure_raw'][1])
        np.testing.assert_allclose(gradients['total_raw'], gradients['total_unconditional'])

    def test_finite_sample_loo_and_singletons(self):
        np.testing.assert_allclose(loo(np.array([[2., 8., 5.]])), [[6.5, 3.5, 5.]])
        policy = IndependentPolicy()
        v = np.array([[0., 1.]])
        u = np.zeros_like(v)
        f = np.array([[0., 1.]])
        estimates, details = sampled_gradients(policy, v, u, f)
        expected_g = ((v - loo(v))[:, :, None] * policy.scores(v, u)).mean(1)
        np.testing.assert_allclose(estimates['R2'], expected_g)
        self.assertEqual(details['singleton_fraction'], 1.)

    def test_unconditional_loo_is_unbiased_by_pair_enumeration(self):
        policy = IndependentPolicy()
        v, u, f, weights = policy.enumerate()
        i, j = np.meshgrid(np.arange(len(v)), np.arange(len(v)), indexing='ij')
        batches = np.column_stack((i.ravel(), j.ravel()))
        estimates, _ = sampled_gradients(policy, v[batches], u[batches], f[batches], neighbors=1)
        pair_weights = (weights[:, None] * weights[None, :]).ravel()
        for method in ('R0', 'R1'):
            np.testing.assert_allclose(pair_weights @ estimates[method],
                                       policy.exact_gradients()['total_raw'], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
