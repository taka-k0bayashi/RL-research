import unittest
import numpy as np

from rl_lab.algorithms.risky_progress_distribution import (
    statistics, natural_components, project_expectation, metric, score_fisher_decomposition,
    directions, bounded_update, kl)
from rl_lab.algorithms.risky_progress_learning import V, U, Q
from rl_lab.algorithms.risky_progress_constrained import local_step, cpo_update, safeguard
from rl_lab.algorithms.risky_progress_natural import geometry, exact_kl


class DistributionGeometryTests(unittest.TestCase):
    def test_fisher_and_conditional_score_decomposition(self):
        theta = np.array([0., -.8, .2, -.4, 1., .7])
        for k in (1, 2, 3):
            fisher, ix, ip, ge, conditional, residual = score_fisher_decomposition(theta, k)
            np.testing.assert_allclose(fisher, ix+ip, atol=1e-15)
            np.testing.assert_allclose(conditional, residual, atol=1e-15)
            np.testing.assert_allclose(conditional[:4], 0., atol=1e-16)
            self.assertEqual(np.linalg.matrix_rank(ix), 4)
            self.assertGreater(ip[-1, -1], 0)
            state = statistics(theta[None], np.array([k]))
            _, raw, cond = natural_components(state, np.array([True]))
            np.testing.assert_allclose(np.linalg.solve(fisher, ge), raw[0, 1:], atol=1e-13)
            np.testing.assert_allclose(np.linalg.solve(fisher, conditional), cond[0, 1:], atol=1e-13)
            # Central finite differences independently verify ordinary cost covector.
            numeric = []
            for i in range(1, 6):
                displacement = np.eye(6)[i]*1e-5
                plus = statistics((theta+displacement)[None], np.array([k]))['failure_rate'][0]
                minus = statistics((theta-displacement)[None], np.array([k]))['failure_rate'][0]
                numeric.append(-(plus-minus)/2e-5)
            np.testing.assert_allclose(ge, numeric, atol=1e-10)

    def test_mean_preserving_shape_direction(self):
        state = statistics(np.zeros((1, 6)), np.array([2]))
        goal, raw, cond = natural_components(state, np.array([True]))
        projected = project_expectation(state, goal, raw)
        self.assertLess(abs(metric(state, goal, projected)[0]), 1e-16)
        self.assertGreater(np.linalg.norm(projected[0, :5]), 0.)
        np.testing.assert_array_equal(cond[0, :5], 0.)
        # Three-speed analytic example in the request, expressed in centered gauge.
        v = np.array([0., .5, 1.]); centered = v-v.mean()
        d = -v**2+np.dot(centered, v**2)/np.dot(centered, centered)*v
        np.testing.assert_allclose(d-d.mean(), [-1/12, 1/6, -1/12], atol=1e-15)

    def test_linear_and_one_parameter_equivalences(self):
        for categorical, k in [(True, 1), (False, 1), (False, 2), (False, 3)]:
            theta = np.tile(np.r_[.6*V, -.4], (3, 1))
            s = statistics(theta, np.full(3, k))
            _, exclusion = directions(s, np.full(3, categorical), np.array(['N2', 'N3', 'N5']))
            np.testing.assert_allclose(exclusion, np.tile(exclusion[0], (3, 1)), atol=1e-15)

    def test_kl_and_exclusion_distribution_protection(self):
        theta = np.tile(np.r_[.2*V, .1], (6, 1))
        s = statistics(theta, np.full(6, 3))
        full, extra = directions(s, np.ones(6, bool), np.array([f'N{i}' for i in range(6)]))
        next_theta, _ = bounded_update(theta, s, full)
        self.assertTrue((kl(s, next_theta-theta) <= 1e-5*(1+1e-9)).all())
        pnew = statistics(next_theta, np.full(6, 3))
        direct = (s['pv']*np.log(s['pv']/pnew['pv'])).sum(-1)+(s['pu']*np.log(s['pu']/pnew['pu'])).sum(-1)
        np.testing.assert_allclose(kl(s, next_theta-theta), direct, atol=1e-15)
        after_extra, _ = bounded_update(theta, s, 5*extra)
        np.testing.assert_array_equal(after_extra[[0, 2, 4, 5], :5], theta[[0, 2, 4, 5], :5])
        self.assertGreater(np.linalg.norm(after_extra[3, :5]-theta[3, :5]), 0.)


class ConstrainedUpdateTests(unittest.TestCase):
    def test_local_cpo_against_brute_disk(self):
        g = np.array([1., .3]); c = np.array([.8, -.2]); f = np.array([.4, 1.2]); r = .2
        for violation in [-.2, -.01, .01]:
            d, recovery = local_step(g, c, f, violation, r)
            self.assertFalse(recovery)
            self.assertLessEqual(c@d, -violation+1e-12)
            self.assertLessEqual((f*d*d).sum(), r*r+1e-12)
            angles = np.linspace(0, 2*np.pi, 100001)
            candidates = r*np.column_stack([np.cos(angles), np.sin(angles)])/np.sqrt(f)
            candidates = candidates[candidates@c <= -violation]
            self.assertGreaterEqual(g@d+1e-9, (candidates@g).max())
        d, recovery = local_step(g, c, f, 1., r)
        self.assertTrue(recovery)
        self.assertLess(c@d, 0.)

    def test_actual_cost_recovery_and_restricted_coordinate(self):
        for frozen in [False, True]:
            phi = np.zeros(2)
            c0 = geometry(phi[None])['failure_rate'][0]
            for update in [lambda x: cpo_update(x, frozen),
                           lambda x: safeguard(x, x+np.array([.1, 0.]), frozen)]:
                new, info = update(phi)
                self.assertTrue(info['accepted'])
                self.assertLess(geometry(new[None])['failure_rate'][0], c0)
                self.assertLessEqual(exact_kl(geometry(phi[None]), (new-phi)[None])[0], .001*(1+1e-10))
                if frozen:
                    self.assertEqual(new[1], -3*new[0])

    def test_distribution_protection_in_shared_restricted_family(self):
        # P3 has I_X=Var(v)>0 on its sole parameter: ker(I_X)={0}.
        state = geometry(np.array([[0., 0.]]))
        self.assertGreater(state['var_v'][0], 0.)
        self.assertEqual(np.linalg.matrix_rank(np.array([[state['var_v'][0]]])), 1)


if __name__ == '__main__':
    unittest.main()
