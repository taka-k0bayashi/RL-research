"""Protect final evaluation constraint and the independent dual target."""
import unittest
from unittest.mock import patch
import torch
from studies.reward_design.risky_corridor.safety_margin import learner
from studies.reward_design.risky_corridor.safety_margin.run_experiment import configured


class SafetyMarginTests(unittest.TestCase):
    def test_dual_target_does_not_change_evaluation_or_readiness(self):
        for method,target in [('T0',.15),('T1',.12),('T2',.10)]:
            cfg=configured(method)
            self.assertEqual(cfg['constraint'],.15)
            state=dict(remove_step=40,ready_step=80,seen_successes=1,beta=.2,composite_initialized=False)
            data={'reward':torch.tensor([[[0.,0.,1.],[0.,0.,0.]]])}
            def fake(*args):return {'scale':1.,'policy_kl':0.},torch.zeros(1)
            with patch.object(learner.prior,'mc_update',side_effect=fake):
                _,_=learner.update(None,None,data,method,81,state,cfg,None,0)
            self.assertAlmostEqual(state['beta'],.2+.5-target)

    def test_all_late_treatments_share_delay_only_gates(self):
        for i in range(6):
            method=f'T{i}';cfg=configured(method);state=learner.initial_state(method,cfg)
            self.assertEqual(learner.controls(method,41,state,cfg),(2.,'ppo'))
            state.update(remove_step=61,ready_step=110,seen_successes=1)
            self.assertEqual(learner.controls(method,110,state,cfg),(0.,'ppo'))
            expected='mc' if i==3 else 'standard' if i==4 else 'ppo' if i==5 else 'pd'
            self.assertEqual(learner.controls(method,111,state,cfg),(0.,expected))


if __name__=='__main__':unittest.main()
