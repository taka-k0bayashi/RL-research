import unittest
import numpy as np

from rl_lab.algorithms.risky_progress_skill import (
    V, U, FAILURE, MU, INITIAL_V, initial_parameters, statistics, components,
    categorical_fisher_and_gradients, metric, exact_kl, projected_exclusion,
    reference_skill_step, update)


class ReferenceSkillTests(unittest.TestCase):
    def test_failure_and_conditional_optima(self):
        self.assertTrue(((FAILURE >= 0.) & (FAILURE <= 1.)).all())
        for i in range(1, 5):
            self.assertEqual(U[FAILURE[i].argmin()], 2*V[i]-1)
            self.assertAlmostEqual(FAILURE[i].min(), .02*V[i])
        np.testing.assert_array_equal(FAILURE[0], 0.)
        s = statistics(initial_parameters())
        np.testing.assert_allclose(s['pv'], INITIAL_V, atol=1e-16)
        self.assertAlmostEqual(s['objective'], .125)
        self.assertAlmostEqual(s['failure_rate'], .0190375)
        self.assertAlmostEqual(s['skill_cost'], .0951875)

    def test_enumerated_fisher_and_finite_differences(self):
        theta = initial_parameters(); theta[1:, 2] += .17
        f, gg, ge, gc = categorical_fisher_and_gradients(theta)
        s = statistics(theta); natural = components(s)
        for g, d in zip([gg, ge, gc], natural):
            np.testing.assert_allclose(np.linalg.solve(f, g), d[:, 1:].ravel(), atol=1e-12)
        direction = np.arange(30).reshape(6, 5)/30.; direction -= direction[:, :1]
        plus, minus = statistics(theta+1e-5*direction), statistics(theta-1e-5*direction)
        self.assertAlmostEqual((plus['objective']-minus['objective'])/2e-5, gg@direction[:, 1:].ravel(), places=10)
        self.assertAlmostEqual(-(plus['failure_rate']-minus['failure_rate'])/2e-5, ge@direction[:, 1:].ravel(), places=10)
        self.assertAlmostEqual(metric(s, direction, direction), direction[:, 1:].ravel()@f@direction[:, 1:].ravel())

    def test_reference_and_actual_can_disagree(self):
        theta = initial_parameters(); a = statistics(theta)
        theta[0] = [0., -20., -20., -20., -20.]
        b = statistics(theta)
        np.testing.assert_array_equal(a['conditional'], b['conditional'])
        self.assertEqual(a['skill_cost'], b['skill_cost'])
        self.assertLess(b['failure_rate'], a['failure_rate']/1e6)

    def test_natural_correction_cancels_speed_occupancy(self):
        first = initial_parameters(); second = first.copy(); second[0, 1:] -= 4.
        for theta in [first, second]:
            f, _, _, gc = categorical_fisher_and_gradients(theta)
            direction = np.linalg.solve(f, gc).reshape(6, 4)
            np.testing.assert_allclose(direction[1:], (-FAILURE)[:, 1:]+FAILURE[:, :1], atol=1e-10)
            np.testing.assert_allclose(direction[0], 0., atol=1e-12)

    def test_kl_chain_rule_and_projection(self):
        theta = initial_parameters(); s = statistics(theta)
        goal, exclusion, _ = components(s)
        projected = projected_exclusion(s, goal, exclusion)
        self.assertGreaterEqual(metric(s, goal, projected), -1e-15)
        final, _, _ = update(theta, 'V0')
        p = s['pv'][:, None]*s['pu']; new = statistics(final)
        pn = new['pv'][:, None]*new['pu']
        direct = (p*np.log(p/pn)).sum()
        self.assertAlmostEqual(exact_kl(s, final-theta), direct, places=14)

    def test_skill_step_preserves_velocity_and_improves_each_speed(self):
        theta = initial_parameters(); before = statistics(theta)
        after_theta, info = reference_skill_step(theta)
        after = statistics(after_theta)
        np.testing.assert_array_equal(theta[0], after_theta[0])
        np.testing.assert_array_equal(theta[1], after_theta[1])
        self.assertTrue((after['conditional'] <= before['conditional']+1e-15).all())
        self.assertLess(after['skill_cost'], before['skill_cost'])
        self.assertLessEqual(exact_kl(before, after_theta-theta), .0005*(1+1e-10))
        self.assertLessEqual(exact_kl(before, after_theta-theta, MU), .0005*(1+1e-10))
        self.assertTrue(info['accepted'])

    def test_cpo_and_composite_actual_cost_and_total_kl(self):
        for method in ['V3', 'V4']:
            theta = initial_parameters()
            for _ in range(50):
                theta, skill, info = update(theta, method)
                self.assertLessEqual(statistics(theta)['failure_rate'], .05+1.01e-12)
                self.assertLessEqual(info['actual_kl'], .001*(1+1e-10))
                self.assertTrue((theta[:, 0] == 0).all())
                if method == 'V4':
                    self.assertLessEqual(statistics(skill)['failure_rate'], .05+1.01e-12)
                    self.assertLessEqual(info['skill_reference_kl'], .0005*(1+1e-10))

    def test_cpo_does_not_stall_on_curved_constraint_boundary(self):
        theta = initial_parameters(); restorations = 0
        for _ in range(300):
            theta, _, info = update(theta, 'V3')
            restorations += info['cost_restorations']
        self.assertGreater(statistics(theta)['objective'], .95)
        self.assertLessEqual(statistics(theta)['failure_rate'], .05+1.01e-12)
        self.assertGreater(restorations, 0)


if __name__ == '__main__':
    unittest.main()
