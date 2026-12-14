import unittest,copy,tempfile,tomllib
from pathlib import Path
import torch,numpy as np
from studies.reward_design.risky_corridor.reward_integration import learner as l
from studies.reward_design.risky_corridor.reward_integration.environment import IntegratedCorridor,evaluate
from studies.reward_design.risky_corridor.reward_integration.run_experiment import HERE,ROOT,train,optimizers
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class Integration(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.cfg=tomllib.loads((HERE/'config.toml').read_text())
        self.cfg.update(epochs=1,fisher_states=64,cg_steps=3,evaluation_environments=32,candidate_episodes=32,checkpoint_interval=1)
        torch.manual_seed(60);self.policy=l.Policy().cuda();self.data=l.collect(self.policy,IntegratedCorridor(128,60,self.cfg))

    def test_mc_cost_and_component_target_separation(self):
        d=self.data;s=l.signals(d,self.cfg,2.);other=l.signals(d,self.cfg,0.)
        cost=d['reward'][:,:,2].sum(0);baseline=(cost.sum()-cost)/127
        torch.testing.assert_close(s['af'],(cost-baseline)[None].expand_as(d['active'])*d['active'],atol=0,rtol=0)
        torch.testing.assert_close(s['th'],other['th'],atol=0,rtol=0)
        total=d['reward'][:,:,0]+2*d['reward'][:,:,1]-20*d['reward'][:,:,2]
        expected=l.ppo.base.gae(total,d['vc'],d['active'],.95)[0]
        torch.testing.assert_close(s['combined'],expected,atol=0,rtol=0)
        self.assertLess(float(d['reward'][:,:,1].sum(0).abs().max()),2e-6)

    def test_candidate_rng_and_prefix_actor_parity(self):
        a=torch.get_rng_state();b=torch.cuda.get_rng_state();evaluate(self.policy,32,12345,self.cfg)
        torch.testing.assert_close(a,torch.get_rng_state(),atol=0,rtol=0)
        torch.testing.assert_close(b,torch.cuda.get_rng_state(),atol=0,rtol=0)
        p=copy.deepcopy(self.policy);q=copy.deepcopy(p);oa=optimizers(p,self.cfg);ob=optimizers(q,self.cfg)
        s=l.signals(self.data,self.cfg,2.);g=score_gradients(p,self.data,torch.stack([s['ag'],s['ah'],s['af']])*self.data['active'])
        torch.manual_seed(987);l.update(p,oa,self.data,'I1',1,self.cfg,g,12345)
        torch.manual_seed(987);l.update(q,ob,self.data,'I5',1,self.cfg,g,12345)
        for k,v in p.state_dict().items():torch.testing.assert_close(v,q.state_dict()[k],atol=0,rtol=0)

    def test_cpo_actual_update_accounting_and_kl(self):
        s=l.signals(self.data,self.cfg,2.);g=score_gradients(self.policy,self.data,torch.stack([s['ag'],s['ah'],s['af']])*self.data['active'])
        stats,delta=l.update(self.policy,optimizers(self.policy,self.cfg),self.data,'I4',1,self.cfg,g,12345)
        self.assertTrue(bool(torch.isfinite(delta).all()));self.assertGreater(stats['candidate_episodes'],0)
        self.assertEqual(stats['candidate_episodes']%32,0)
        self.assertLessEqual(stats['accepted_kl'],self.cfg['kl_limit']+1e-8)
        self.assertGreater(stats['candidate_executed_steps'],0)

    def test_full_state_resume_across_stage_transition(self):
        cfg=dict(self.cfg,trial_updates=4,auxiliary_removal_step=1,constraint_start_step=3,common_budget_steps=1000000000)
        parent=ROOT/'runs/corridor-reward-integration/test-resume';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            full=Path(tmp)/'full';full.mkdir();train(full,cfg,dict(method='I5',seed=60))
            resumed=Path(tmp)/'resumed';resumed.mkdir();train(resumed,cfg,dict(method='I5',seed=60),full,2)
            with np.load(full/'checkpoints/step4.npz') as a,np.load(resumed/'checkpoints/step4.npz') as b:
                for k in a.files:np.testing.assert_array_equal(a[k],b[k])


if __name__=='__main__':unittest.main()
