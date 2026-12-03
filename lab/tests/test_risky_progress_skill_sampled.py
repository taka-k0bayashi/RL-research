import unittest
from unittest.mock import patch
import numpy as np

from rl_lab.algorithms.risky_progress_skill import initial_parameters, MU
from rl_lab.algorithms.risky_progress_skill_sampled import policy, draw, estimates, update


class SampledSkillTests(unittest.TestCase):
    def test_sampled_score_gradient_matches_explicit_scores(self):
        theta = initial_parameters(); state = policy(theta)
        c, f = draw(theta, np.random.default_rng(2), 128)
        raw, conditional = estimates(state, c, f)
        # Known-policy Fisher times natural tangent must reproduce the
        # direct sample-score covector, including shared-speed LOO.
        from rl_lab.algorithms.risky_progress_skill import categorical_fisher_and_gradients
        fisher = categorical_fisher_and_gradients(theta)[0]
        score = np.zeros((5,5,24))
        for v in range(5):
            score[v,:, :4] = np.eye(5)[v,1:]-state['pv'][1:]
            score[v,:,4+4*v:8+4*v] = np.eye(5)[:,1:]-state['pu'][v,1:]
        direct = -np.einsum('ij,ija->a', f, score)/128
        np.testing.assert_allclose(fisher@raw[:,1:].ravel(), direct, atol=1e-14)
        n = c.sum(-1); fs = f.sum(-1)
        term = np.divide(n[:,None]*f-fs[:,None]*c, (n-1)[:,None],
                         out=np.zeros((5,5)), where=(n>1)[:,None])
        cond_direct = -np.einsum('ij,ija->a',term,score)/128
        np.testing.assert_allclose(fisher@conditional[:,1:].ravel(),cond_direct,atol=1e-14)
        np.testing.assert_allclose(conditional[0],0.,atol=1e-15)

    def test_no_truth_leak_and_fixed_total_observations(self):
        config = dict(slot_size=64, kl_ceiling=.001, skill_budget_fraction=.5, delta=.05, penalty=5., nominal_rate=.1)
        for method in ['V0','V1','V2','V3','V4']:
            theta = initial_parameters()
            final, info = update(theta,method,np.random.default_rng(4),config)
            self.assertEqual(info['observations'],256)
            if method == 'V4':
                self.assertEqual(info['counts'][0,0].sum(),0)
            supplied = list(zip(info['counts'].astype(np.uint8),info['failures'].astype(np.uint8)))
            # No access to simulator truth is permitted during replay/learning.
            with patch('rl_lab.algorithms.risky_progress_skill_sampled.draw', side_effect=AssertionError('oracle draw')):
                repeated, again = update(theta,method,None,config,supplied)
            np.testing.assert_array_equal(final,repeated)
            self.assertLessEqual(info['actual_kl'],.001*(1+1e-9))

    def test_singleton_and_no_failures_have_zero_skill_signal(self):
        state = policy(initial_parameters()); counts=np.zeros((5,5),int); counts[1,2]=1; counts[0,2]=63
        failures=np.zeros_like(counts); failures[1,2]=1
        _, conditional=estimates(state,counts,failures)
        np.testing.assert_array_equal(conditional[2],0.)
        raw,conditional=estimates(state,counts,np.zeros_like(counts))
        np.testing.assert_array_equal(raw,0.); np.testing.assert_array_equal(conditional,0.)


if __name__ == '__main__':
    unittest.main()
