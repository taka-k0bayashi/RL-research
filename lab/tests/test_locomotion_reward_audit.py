import unittest
import numpy as np
from rl_lab.envs import make_environment
from studies.reward_design.locomotion2d.early_termination.learner import GROUPS,RewardView,terminal_tail,transform


class RewardAuditTest(unittest.TestCase):
    def test_remaining_tail_matches_explicit_future_sum(self):
        for gamma in [0.,.99,1.]:
            for remaining in [0,1,127,499]:
                self.assertAlmostEqual(terminal_tail(.03,gamma,remaining),sum(.03*gamma**k for k in range(1,remaining+1)))
        self.assertEqual(transform(-2.,False,300,'B2',.03,.99),-2.)
        self.assertLess(transform(-2.,True,300,'B2',.03,.99),-2.)
        self.assertEqual(transform(-2.,True,300,'B3',.03,.99),0.)

    def test_grouping_changes_reward_only(self):
        base=make_environment('a2_2d');grouped=RewardView(make_environment('a2_2d'),'A3',0.,.99)
        try:
            np.testing.assert_array_equal(base.reset(3),grouped.reset(3))
            for t in range(10):
                action=np.full(8,.1*t);a=base.step_detailed(action);b=grouped.step_detailed(action)
                np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[2:4],b[2:4]);self.assertEqual(a[4]['raw_reward_terms'],b[4]['raw_reward_terms'])
                self.assertAlmostEqual(b[1],sum(a[4]['weighted_reward_terms'][k] for k in GROUPS['A3']))
        finally:base.close();grouped.close()


if __name__=='__main__':unittest.main()
