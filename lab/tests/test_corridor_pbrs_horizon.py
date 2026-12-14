import copy
import tempfile
import tomllib
import unittest
from pathlib import Path
import numpy as np
import torch
from studies.reward_design.risky_corridor.pbrs_horizon import learner as l
from studies.reward_design.risky_corridor.pbrs_horizon.run_experiment import HERE, ROOT, optimizers, train, specifications
from studies.reward_design.risky_corridor.pbrs_control import learner as old
from studies.reward_design.risky_corridor.pbrs_mechanism.learner import PotentialCorridor
from studies.reward_design.risky_corridor.sparse_shaping.environment import evaluate


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class Horizon(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=tomllib.loads((HERE/'config.toml').read_text())
        self.cfg.update(epochs=1,evaluation_environments=32)
        torch.manual_seed(30); self.policy=l.Policy().cuda()
        self.data=l.collect(self.policy,PotentialCorridor(128,30,'S2',self.cfg))

    def test_actor_horizon_target_separation_and_terminal_identity(self):
        d=self.data; mask=d['active']; expected=None
        for lam in [0.,.5,.9,.95,.99,1.]:
            s=l.signals(d,self.cfg,lam)
            if expected is None:
                expected=s['th']
            torch.testing.assert_close(s['th'],expected,rtol=0,atol=0)
        zero=l.signals(d,self.cfg,1.,True)['ah']
        torch.testing.assert_close(zero[mask],-d['phi'][mask],atol=2e-6,rtol=1e-5)
        self.assertEqual(float(d['vh'].abs().max()),0.)
        next_value=torch.cat([d['vh'][1:],torch.zeros_like(d['vh'][:1])])
        next_active=torch.cat([mask[1:],torch.zeros_like(mask[:1])])
        expected=(d['reward'][:,:,1]+next_value*next_active-d['vh'])*mask
        torch.testing.assert_close(l.signals(d,self.cfg,0.)['ah'],expected,atol=1e-7,rtol=1e-5)

    def test_historical_update_parity(self):
        for zero in [False,True]:
            p=copy.deepcopy(self.policy); q=copy.deepcopy(p)
            a=optimizers(p,self.cfg,0. if zero else 1.)
            b=optimizers(q,self.cfg,0. if zero else 1.)
            torch.manual_seed(91); l.update(p,a,self.data,self.cfg,2.,.95,zero)
            torch.manual_seed(91); old.update(q,b,self.data,self.cfg,2.)
            for name, value in p.state_dict().items():
                torch.testing.assert_close(value,q.state_dict()[name],atol=0,rtol=0)

    def test_decision_boundaries_and_independent_evaluation(self):
        c=self.cfg
        self.assertFalse(l.remove_now('D2',0,1.,0.,c))
        self.assertFalse(l.remove_now('D2',9,1.,0.,c))
        self.assertTrue(l.remove_now('D2',10,.2,8.,c))
        self.assertFalse(l.remove_now('D3',10,.799,0.,c))
        self.assertTrue(l.remove_now('D5',10,.2,.5,c))
        self.assertFalse(l.remove_now('D5',10,.199,.5,c))
        self.assertFalse(l.remove_now('D4',10,1.,.501,c))
        before=torch.get_rng_state(); cuda=torch.cuda.get_rng_state()
        evaluate(self.policy,32,29000001,'S2',c,1.)
        torch.testing.assert_close(torch.get_rng_state(),before,atol=0,rtol=0)
        torch.testing.assert_close(torch.cuda.get_rng_state(),cuda,atol=0,rtol=0)

    def test_full_state_resume_with_irreversible_removal(self):
        cfg=dict(self.cfg,trial_updates=3,checkpoint_interval=1,decision_interval=1)
        # Deterministic decision trigger at update1; exercise saved switch state.
        spec=next(s for s in specifications() if s['tag']=='D4' and s['seed']==40)
        cfg['gradient_ratio_threshold']=1e20; cfg['decision_environments']=32
        parent=ROOT/'runs/corridor-pbrs-horizon/test-resume'; parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            full=Path(tmp)/'full'; full.mkdir(); result=train(full,cfg,spec)
            self.assertEqual(result['switch_step'],1)
            suffix=Path(tmp)/'suffix'; suffix.mkdir(); result=train(suffix,cfg,spec,full,2)
            self.assertEqual(result['switch_step'],1)
            with np.load(full/'checkpoints/step3.npz') as a,np.load(suffix/'checkpoints/step3.npz') as b:
                for name in a.files:
                    np.testing.assert_array_equal(a[name],b[name])


if __name__=='__main__':
    unittest.main()
