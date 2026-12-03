import unittest

import numpy as np

from rl_lab.algorithms.risky_progress_natural import (
    geometry, fisher_matrix, inverse_fisher, covector_to_theta, tangent_to_theta,
    metric_project, exact_kl, matched_steps, update_directions, to_phi)
from rl_lab.envs.risky_progress import IndependentPolicy
from rl_lab.algorithms.risky_progress_exact import CoupledPolicy


class NaturalGradientTests(unittest.TestCase):
    def test_exact_fisher_and_inverse_against_enumeration(self):
        phi = np.array([[.4, -.3]]*4)
        k = np.array([0., 1., 3., 3.]); frozen = np.array([False]*3+[True])
        state = geometry(phi)
        matrices = fisher_matrix(state, k, frozen)
        v, u, _, weights = IndependentPolicy(.4, -.3).enumerate()
        independent_score = IndependentPolicy(.4, -.3).scores(v, u)
        for i in range(4):
            score = independent_score.copy(); score[:, 0] -= k[i]*score[:, 1]
            if frozen[i]:
                score[:, 1] = 0.
            expected = np.einsum('n,ni,nj->ij', weights, score, score)
            np.testing.assert_allclose(matrices[i], expected, atol=1e-15)
        natural = tangent_to_theta(inverse_fisher(state['ge_phi'], state, k, frozen), k, frozen)
        covector = covector_to_theta(state['ge_phi'], k, frozen)
        for i in range(4):
            dims = 1 if frozen[i] else 2
            np.testing.assert_allclose(natural[i, :dims], np.linalg.solve(matrices[i, :dims, :dims], covector[i, :dims]), atol=1e-14)

    def test_coordinate_invariance_and_metric_projection(self):
        phi = np.array([[.7, .2]]*3)
        k, frozen = np.array([0., 1., 3.]), np.array([False]*3)
        state = geometry(phi)
        for method in 'DEFG':
            _, direction, _ = update_directions(state, k, frozen, np.full(3, method))
            np.testing.assert_allclose(direction, np.broadcast_to(direction[0], direction.shape), atol=1e-14)
        projected, zero = metric_project(state['gg_phi'], state['ge_phi'], state, k, frozen)
        self.assertFalse(zero.any())
        self.assertTrue(((state['gg_phi']*projected).sum(-1) >= -1e-15).all())

    def test_exact_kl_and_shared_matching(self):
        phi = np.array([[.4, -.3]]*4)
        delta = np.array([[.03, -.02], [-.2, .1], [.04, .3], [.2, -.3]])
        state = geometry(phi)
        new = geometry(phi+delta)
        direct = sum((state[key]*(np.log(state[key])-np.log(new[key]))).sum(-1) for key in ('pv', 'pu'))
        np.testing.assert_allclose(exact_kl(state, delta), direct, atol=5e-16)
        steps, target, stationary = matched_steps(state, delta)
        self.assertFalse(stationary.any())
        np.testing.assert_allclose(exact_kl(state, steps[:, None]*delta), target, rtol=1e-10, atol=1e-16)

    def test_concentrated_limits_and_restricted_policy(self):
        state = geometry(np.array([[500., 500.], [500., 500.]]))
        tangent = inverse_fisher(state['gc_phi'], state, np.zeros(2), np.zeros(2, dtype=bool))
        np.testing.assert_allclose(tangent[:, 1], .1225, rtol=1e-12)
        self.assertTrue((exact_kl(state, np.full((2, 2), .1)) > 0).all())
        k, frozen = np.array([3.]), np.array([True])
        state = geometry(np.array([[.7, -2.1]]))
        for method in 'ABCDEFG':
            theta_direction, phi_direction, _ = update_directions(state, k, frozen, np.array([method]))
            self.assertEqual(theta_direction[0, 1], 0.)
            np.testing.assert_allclose(phi_direction, to_phi(theta_direction, k))

    def test_zero_metric_and_stationary_direction(self):
        state = geometry(np.zeros((2, 2)))
        direction = np.array([[0., 0.], [.2, -.3]])
        steps, target, stationary = matched_steps(state, direction)
        self.assertTrue(stationary[0]); self.assertFalse(stationary[1])
        self.assertEqual(steps[0], 0.)
        self.assertGreater(target, 0.)
        np.testing.assert_allclose(exact_kl(state, steps[:, None]*direction)[1], target, rtol=1e-10)
        state['var_v'][:] = 0.; state['var_u'][:] = 0.
        zeros = np.zeros((2, 2))
        projected, zero = metric_project(zeros, zeros, state, np.zeros(2), np.zeros(2, dtype=bool))
        self.assertTrue(zero.all())
        np.testing.assert_array_equal(projected, zeros)

    def test_kl_saturation_is_not_reported_as_a_matched_update(self):
        state = geometry(np.array([[0., 0.], [500., 500.]]))
        direction = np.ones((2, 2))
        steps, target, inactive = matched_steps(state, direction)
        self.assertFalse(inactive[0]); self.assertTrue(inactive[1])
        self.assertEqual(steps[1], 0.)
        self.assertGreaterEqual(target, 1e-12)
        actual_delta = state['phi']+steps[:, None]*direction-state['phi']
        actual = exact_kl(state, actual_delta)
        self.assertEqual(actual[1], 0.)
        self.assertAlmostEqual(actual[0], target, places=14)

    def test_kl_at_negative_endpoint_and_restricted_retraction(self):
        phi = np.array([[69., -207.], [500., -1500.]])
        state = geometry(phi)
        # u is concentrated at -1; its KL is negligible, not an O(ulp) offset.
        change = np.array([[.03, -.09], [.03, -.09]])
        speed_only = exact_kl(state, np.stack((change[:, 0], np.zeros(2)), -1))
        np.testing.assert_allclose(exact_kl(state, change), speed_only, rtol=1e-12, atol=0.)
        direction = np.array([[1., -3.], [1., -3.]])
        rates, target, inactive = matched_steps(state, direction, coupling=np.full(2, 3.), frozen=np.ones(2,dtype=bool))
        proposed = phi+rates[:, None]*direction; proposed[:, 1] = -3*proposed[:, 0]
        actual = exact_kl(state, proposed-phi)
        np.testing.assert_allclose(actual[~inactive], target, rtol=1e-8, atol=0.)

    def test_ordinary_controls_match_existing_exact_implementation(self):
        for k, frozen in [(0., False), (1., False), (3., False), (3., True)]:
            theta = np.array([[.7, 0. if frozen else -.3]])
            coupling, freezes = np.array([k]), np.array([frozen])
            state = geometry(to_phi(theta, coupling))
            old = CoupledPolicy(*theta[0], k, frozen).statistics()
            for key, original in [('gg_phi', 'objective_gradient'), ('ge_phi', 'exclusion_gradient'),
                                  ('gc_phi', 'conditional_gradient')]:
                np.testing.assert_allclose(covector_to_theta(state[key], coupling, freezes)[0], old[original], atol=1e-15)


if __name__ == '__main__':
    unittest.main()
