import copy
import unittest
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor
from studies.reward_design.risky_corridor.learning_diagnostics.learner import DiagnosticPolicy
from studies.reward_design.risky_corridor.signal_ablation.learner import (
    Policy, actor_parameters, critic_parameters, collect, gae, signals,
    surrogate, loss_parts, flatten, gradient_parts, update)

CONFIG=dict(gae_lambda=.95, failure_penalty=20., ppo_clip=.2, actor_clip=.5,critic_clip=.5,
            entropy=.001, learning_rate=.0003,epochs=2,minibatch_size=16)


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.threads=torch.get_num_threads();torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_initial_actor_rng_and_linked_values(self):
        torch.manual_seed(13);old=DiagnosticPolicy(True);rng=torch.get_rng_state()
        torch.manual_seed(13);new=Policy()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        obs=torch.randn(6,9)
        torch.testing.assert_close(old.actor(obs),new.actor(obs),rtol=0,atol=0)
        g,f,c=new.values(obs,.5)
        torch.testing.assert_close(c,g-20*f,rtol=0,atol=0)
        self.assertTrue(all(a.data_ptr()!=b.data_ptr() for a,b in zip(new.critic.parameters(),new.failure_critic.parameters())))

    def test_gae_linearity_and_terminal_masks(self):
        torch.manual_seed(22)
        g,f=torch.rand(4,3),torch.rand(4,3)
        vg,vf=torch.randn(4,3),torch.randn(4,3)
        active=torch.tensor([[1,1,1],[1,1,1],[0,1,1],[0,0,1]],dtype=torch.bool)
        ag,_,_=gae(g,vg,active,.95);af,_,_=gae(f,vf,active,.95)
        ac,_,_=gae(g-20*f,vg-20*vf,active,.95)
        torch.testing.assert_close(ac,ag-20*af,atol=2e-5,rtol=2e-5)
        a,target,ret=gae(g,vg,active,1.)
        torch.testing.assert_close(target[active],ret[active])
        self.assertTrue((a[~active]==0).all())

    def test_clipping_counterexample_and_component_identity(self):
        ratio=torch.tensor([1.4],requires_grad=True);ag=torch.tensor([1.]);af=torch.tensor([.04]);ac=ag-20*af
        joint=surrogate(ratio,ac).sum()
        separate=(surrogate(ratio,ag)+20*surrogate(ratio,-af)).sum()
        self.assertAlmostEqual(float(joint.detach()),.24,places=6)
        self.assertAlmostEqual(float(separate.detach()),.08,places=6)
        self.assertAlmostEqual(float(torch.autograd.grad(joint,ratio,retain_graph=True)[0]),0.)
        self.assertAlmostEqual(float(torch.autograd.grad(separate,ratio)[0]),-.8,places=6)
        for method in ['B0','B1','B2','B3','B4']:
            r=torch.tensor([.7,1.,1.4],requires_grad=True)
            g=torch.tensor([1.,-.2,.3]);f=torch.tensor([.04,-.1,.02]);a=g-20*f+.13
            lg,le,lr=loss_parts(r,g,f,a,method,20.,.2)
            expected=surrogate(r,g)+20*surrogate(r,-f) if method in ['B2','B4'] else surrogate(r,a)
            torch.testing.assert_close(lg+20*le+lr,expected)

    def test_zero_failure_loo_has_no_residual_cost(self):
        policy=Policy();env=RiskyCorridor(5);env.horizon=8;data=collect(policy,env)
        data['reward'][:,:,2].zero_();data['vf'].fill_(.2)
        for method in ['B3','B4']:
            sig=signals(data,method,CONFIG)
            self.assertTrue((sig['af']==0).all())
        # A learned nonzero cost prediction can leave GAE signals after a zero-failure batch.
        self.assertGreater(float(signals(data,'B1',CONFIG)['af'].abs().sum()),0.)

    def check_update(self,device):
        torch.manual_seed(5);p=Policy().to(device);env=RiskyCorridor(5,device,seed=9);env.horizon=8
        data=collect(p,env)
        for method in ['B0','B1','B2','B3','B4']:
            policy=copy.deepcopy(p)
            before=flatten(actor_parameters(policy)).clone()
            sig=signals(data,method,CONFIG)
            grads,_=gradient_parts(policy,data,sig,method,CONFIG)
            a=torch.optim.Adam(actor_parameters(policy),lr=.0003)
            c=torch.optim.Adam(critic_parameters(policy,method),lr=.0003)
            stats,delta=update(policy,a,c,data,method,CONFIG,True)
            torch.testing.assert_close(delta,flatten(actor_parameters(policy))-before,rtol=0,atol=0)
            self.assertAlmostEqual(stats['goal_dot_delta'],float(torch.dot(grads[0],delta)),places=5)
            self.assertGreater(stats['actor_delta_norm'],0.)
            self.assertTrue(all(torch.isfinite(v).all() for v in policy.parameters()))

    def test_updates_cpu(self):self.check_update('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_updates_cuda(self):self.check_update('cuda:0')


if __name__=='__main__':unittest.main()
