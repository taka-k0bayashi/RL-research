import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
import torch
from studies.reward_design.risky_corridor.bootstrap_audit import learner as new
from studies.reward_design.risky_corridor.failure_estimation import learner as prior
from studies.reward_design.risky_corridor.signal_ablation import learner as composite
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients,AuditCorridor
from rl_lab.envs.risky_corridor import RiskyCorridor

CFG=dict(gae_lambda=.95,failure_penalty=20.,ppo_clip=.2,actor_clip=.5,critic_clip=.5,entropy=.001,
         learning_rate=.0003,epochs=1,minibatch_size=16,scale_mode='dynamic',fixed_scale=1.)


class AuditTests(unittest.TestCase):
    def setUp(self):self.threads=torch.get_num_threads();torch.set_num_threads(1)
    def tearDown(self):torch.set_num_threads(self.threads)

    def test_zero_noise_and_reproducible_noise(self):
        a=RiskyCorridor(8,seed=7);b=DisturbedCorridor(8,seed=7,sigma=0.)
        for _ in range(10):
            action=torch.tensor([[.8,.1]]).repeat(8,1)
            for x,y in zip(a.step(action)[:2],b.step(action)[:2]):torch.testing.assert_close(x,y,rtol=0,atol=0)
        b=DisturbedCorridor(8,seed=7);c=DisturbedCorridor(8,seed=7)
        torch.testing.assert_close(b.step(action)[0],c.step(action)[0],rtol=0,atol=0)

    def test_reference_course_distribution_matches_estimator(self):
        small=AuditCorridor(128,seed=9);large=AuditCorridor(1024,seed=10)
        small.reset();large.reset()
        torch.testing.assert_close(torch.bincount(large.course),torch.bincount(small.course)*8,rtol=0,atol=0)

    def test_bootstrap_error_decomposition(self):
        e=torch.tensor([[.4],[.2],[-.1],[.3]],dtype=torch.float64)
        mask=torch.ones_like(e,dtype=torch.bool);zero=torch.zeros_like(e)
        for lam in [.95,1.]:
            delta=new.gae(zero,e,mask,lam)[0]-new.gae(zero,zero,mask,lam)[0]
            expected=-e.clone()
            for t in range(len(e)):
                for k in range(1,len(e)-t):expected[t]+=(1-lam)*lam**(k-1)*e[t+k]
            torch.testing.assert_close(delta,expected,rtol=1e-12,atol=1e-12)

    def test_episode_mean_batched_score_matches_direct_gradient(self):
        torch.manual_seed(7);p=new.Policy();env=RiskyCorridor(3);env.horizon=4;d=new.collect(p,env)
        d['active'][2:,0]=False
        weights=torch.randn(2,4,3)*d['active']
        got=score_gradients(p,d,weights)
        for i in range(2):
            mask=d['active'];dist=p.distribution(d['obs'][mask]);lp=dist.log_prob(d['latent'][mask]).sum(-1)
            direct=torch.autograd.grad((lp*weights[i][mask]).sum()/3,new.actor_parameters(p))
            expected=torch.cat([v.flatten() for v in direct])
            torch.testing.assert_close(got[i],expected,rtol=2e-5,atol=1e-6)

    def test_actor_lambda_does_not_change_fixed_critic_target(self):
        p=new.Policy();env=RiskyCorridor(3);env.horizon=5;d=new.collect(p,env);d['vf'].fill_(.3)
        x=new.signals(d,'C0',dict(CFG,failure_actor_lambda=.95,failure_target_lambda=.95))
        y=new.signals(d,'C0',dict(CFG,failure_actor_lambda=1.,failure_target_lambda=.95))
        torch.testing.assert_close(x['tf'],y['tf'],rtol=0,atol=0)
        self.assertGreater(float((x['af']-y['af']).abs().sum()),0.)

    def test_full_training_requires_substantive_feasibility(self):
        from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import require_admission
        cfg=dict(disturbance_sigma=.8,seeds=[0],feasibility_episodes=5000)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'feasibility';folder.mkdir()
            gate=dict(feasible=True,pilot=False,sigma=.8,seeds=[0],episodes_per_condition=5000)
            (folder/'admission.json').write_text(json.dumps(gate))
            with (folder/'feasibility.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['controller','progress','failure']);w.writeheader()
                w.writerows([dict(controller='maximum_acceleration',progress=60,failure=.1),dict(controller='speed4.5',progress=50,failure=.02)])
            require_admission(root/'train',cfg)
            gate['pilot']=True;(folder/'admission.json').write_text(json.dumps(gate))
            with self.assertRaises(AssertionError):require_admission(root/'train',cfg)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_update_and_exact_reuse_parity(self):
        torch.manual_seed(8);p=new.Policy().cuda();env=DisturbedCorridor(4,'cuda:0',4,0.);env.horizon=5;d=new.collect(p,env)
        for method in ['R0','PPO','C0','C1','C4','C5']:
            x=copy.deepcopy(p);torch.manual_seed(555)
            a=torch.optim.Adam(new.actor_parameters(x),lr=.0003);c=torch.optim.Adam(new.critic_parameters(x,method),lr=.0003)
            stats,delta=new.update(x,a,c,d,method,CFG)
            self.assertGreater(stats['actor_delta_norm'],0.)
            if method in ['C0','C1','C4','C5','PPO']:
                module=composite if method=='PPO' else prior;old_method='B0' if method=='PPO' else method
                y=copy.deepcopy(p);torch.manual_seed(555)
                a=torch.optim.Adam(module.actor_parameters(y),lr=.0003);c=torch.optim.Adam(module.critic_parameters(y,old_method),lr=.0003)
                _,old_delta=module.update(y,a,c,d,old_method,CFG)
                torch.testing.assert_close(delta,old_delta,rtol=0,atol=0)
                for k in x.state_dict():torch.testing.assert_close(x.state_dict()[k],y.state_dict()[k],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
