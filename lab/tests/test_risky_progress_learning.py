import unittest

import numpy as np

from rl_lab.algorithms.risky_progress_exact import CoupledPolicy
from rl_lab.algorithms.risky_progress_learning import (
    VV, UU, FF, moments, outcome_distribution, count_gradients, auxiliary_gradient)


class SampledLearningTests(unittest.TestCase):
    def test_vectorized_moments_match_enumeration(self):
        theta = np.array([[.4, -.3]]*3+[[.4, 0.]])
        k = np.array([0., 1., 3., 3.]); frozen = np.array([False]*3+[True])
        stats = moments(theta, k, frozen)
        for i in range(4):
            exact = CoupledPolicy(*theta[i], k[i], frozen[i]).statistics()
            for key, ref in [('gg', 'objective_gradient'), ('ge', 'exclusion_gradient'),
                             ('gc', 'conditional_gradient')]:
                np.testing.assert_allclose(stats[key][i], exact[ref], atol=1e-15)
        probability = outcome_distribution(stats)
        np.testing.assert_allclose(probability.sum(1), 1.)
        np.testing.assert_allclose(probability @ FF, stats['failure_rate'])

    def test_counts_match_explicit_leave_one_out(self):
        theta = np.array([[.4, -.3]])
        k, frozen = np.array([3.]), np.array([False])
        stats = moments(theta, k, frozen)
        # Include repeated outcomes, a two-sample speed group and a singleton.
        indices = np.array([0, 0, 9, 12, 19, 31])
        counts = np.bincount(indices, minlength=50)[None]
        result = count_gradients(counts, stats, k, frozen)
        v, u, f = VV[indices], UU[indices], FF[indices]
        du = u-stats['mean_u'][0]
        z = np.stack((v-stats['objective'][0]-3*du, du), -1)
        def loo(x):
            return x-(x.sum()-x)/(len(x)-1)
        np.testing.assert_allclose(result['gg'][0], (loo(v)[:, None]*z).mean(0), atol=1e-15)
        np.testing.assert_allclose(result['ge'][0], (-loo(f)[:, None]*z).mean(0), atol=1e-15)
        conditional = np.zeros(len(v))
        for i in range(len(v)):
            others = (v == v[i]) & (np.arange(len(v)) != i)
            if others.any():
                conditional[i] = f[others].mean()-f[i]
        np.testing.assert_allclose(result['gc'][0], (conditional[:, None]*z).mean(0), atol=1e-15)
        self.assertAlmostEqual(result['singleton_fraction'][0], 1/6)

    def test_auxiliary_gradient_finite_difference(self):
        theta = np.array([[.4, -.3]])
        k, frozen = np.array([3.]), np.array([False])
        stats = moments(theta, k, frozen)
        gradient = auxiliary_gradient(stats, k, frozen)
        numeric = np.zeros(2)
        for j in range(2):
            plus, minus = theta.copy(), theta.copy()
            plus[0, j] += 1e-5; minus[0, j] -= 1e-5
            def expectation(x):
                return float(outcome_distribution(moments(x, k, frozen))[0] @ (1-VV*(UU-.5)**2/4))
            numeric[j] = (expectation(plus)-expectation(minus))/2e-5
        np.testing.assert_allclose(gradient[0], numeric, atol=1e-10)

    def test_one_step_auxiliary_meta_gradient(self):
        theta = np.array([[.4, -.3]])
        k, frozen = np.array([3.]), np.array([False])
        state = moments(theta, k, frozen)
        gh = auxiliary_gradient(state, k, frozen)
        base = state['gg']+5*state['gc']
        alpha, lr = 1.2, .1
        future = moments(theta+lr*(base+alpha*gh), k, frozen)
        analytic = lr*float((future['gg']*gh).sum())
        def outer(weight):
            return float(moments(theta+lr*(base+weight*gh), k, frozen)['objective'][0])
        numeric = (outer(alpha+1e-4)-outer(alpha-1e-4))/2e-4
        self.assertAlmostEqual(analytic, numeric, places=10)


if __name__ == '__main__':
    unittest.main()
