import unittest

import numpy as np

from rl_lab.algorithms.risky_progress_learning import moments, outcome_distribution, VV, UU, FF
from rl_lab.envs.risky_progress_mdp import enumerate_mdp


class MdpTests(unittest.TestCase):
    def test_gradient_and_absorbing_statistics(self):
        theta = np.array([[.4, -.3], [.4, 0.]])
        k, frozen = np.array([3., 3.]), np.array([False, True])
        state = enumerate_mdp(theta, k, frozen)
        bandit = moments(theta, k, frozen)
        survival = 1-bandit['failure_rate']
        np.testing.assert_allclose(state['failure_rate'], 1-survival**4, atol=1e-15)
        np.testing.assert_allclose(state['objective'], bandit['objective']*sum(survival**t for t in range(4))/4)
        np.testing.assert_allclose(state['failure_rate'], 4*state['objective']*state['reference_failure'])
        for j in range(2):
            plus, minus = theta.copy(), theta.copy()
            plus[:, j] += 1e-5; minus[:, j] -= 1e-5
            plus[frozen, 1] = 0.; minus[frozen, 1] = 0.
            a, b = enumerate_mdp(plus, k, frozen), enumerate_mdp(minus, k, frozen)
            for metric, grad, sign in [('objective', 'gg', 1), ('failure_rate', 'ge', -1)]:
                np.testing.assert_allclose(state[grad][:, j], sign*(a[metric]-b[metric])/2e-5, atol=1e-10)

    def test_post_outcome_conditioning_against_explicit_paths(self):
        theta, k, frozen = np.array([[.4, -.3]]), np.array([1.]), np.array([False])
        bandit = moments(theta, k, frozen)
        probability = outcome_distribution(bandit)[0]
        du = UU-bandit['mean_u'][0]
        score = np.stack((VV-bandit['objective'][0]-du, du), -1)
        # Full explicit enumeration of the two-step paths, with no action after failure.
        paths = []
        for i in range(50):
            if FF[i]:
                paths.append((VV[i]/2, 1., probability[i], score[i]))
            else:
                for j in range(50):
                    paths.append(((VV[i]+VV[j])/2, FF[j], probability[i]*probability[j], score[i]+score[j]))
        gradient = np.zeros(2)
        for x in {p[0] for p in paths}:
            group = [p for p in paths if p[0] == x]
            mass = sum(p[2] for p in group)
            baseline = sum(p[1]*p[2] for p in group)/mass
            gradient += sum((baseline-p[1])*p[2]*p[3] for p in group)
        state = enumerate_mdp(theta, k, frozen, horizon=2)
        np.testing.assert_allclose(gradient, state['gc'][0], atol=1e-15)


if __name__ == '__main__':
    unittest.main()
