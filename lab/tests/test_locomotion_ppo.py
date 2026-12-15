import unittest
import numpy as np
import torch
from rl_lab.envs import make_environment
from rl_lab.algorithms.locomotion_ppo import Policy,gae,update


class LocomotionPPOTest(unittest.TestCase):
    def test_finite_end_zeroes_bootstrap_and_reset_credit(self):
        reward=torch.tensor([[1.],[2.],[4.]])
        advantage,target=gae(reward,torch.zeros_like(reward),torch.full_like(reward,100.),torch.tensor([[True],[True],[True]]),1.,1.)
        torch.testing.assert_close(target,reward)
        advantage,target=gae(reward[:2],torch.zeros_like(reward[:2]),torch.zeros_like(reward[:2]),torch.tensor([[False],[True]]),1.,1.)
        torch.testing.assert_close(target,torch.tensor([[3.],[2.]]))

    def test_distinct_end_flags_and_unweighted_terms(self):
        env=make_environment('a2_2d',dict(episode_seconds=.02,initial_joint_noise=0.))
        try:
            env.reset(0);_,reward,term,trunc,info=env.step_detailed(np.zeros(8))
            self.assertFalse(term);self.assertTrue(trunc);self.assertEqual(info['remaining_time'],0.)
            self.assertAlmostEqual(reward,sum(info['weighted_reward_terms'].values()))
            self.assertEqual(info['raw_reward_terms']['termination'],0.)
            env.reset(0);env._base.angle=2.;env.step_detailed(np.zeros(8));self.assertTrue(env.terminated)
            env.reset(0);self.assertFalse(env.terminated);self.assertFalse(env.truncated)
        finally:env.close()

    @unittest.skipUnless(torch.cuda.is_available(),'Actual CUDA update required; no CPU fallback')
    def test_cuda_ppo_updates_and_round_trip(self):
        torch.set_num_threads(1);torch.manual_seed(7);p=Policy(30,8).cuda();opt=torch.optim.Adam(p.parameters(),lr=.0003)
        obs=torch.randn(2,16,30,device='cuda');remaining=torch.rand(2,16,device='cuda')
        with torch.no_grad():
            dist=p.distribution(obs);actions=dist.sample();logp=dist.log_prob(actions).sum(-1)
        data=dict(obs=obs,remaining=remaining,actions=actions,logp=logp,advantages=actions.sum(-1),targets=torch.randn(2,16,device='cuda'))
        stats=update(p,opt,data,dict(epochs=2,minibatch_size=16,entropy=.001,ppo_clip=.2))
        self.assertGreater(stats['actor_delta_norm'],0);self.assertTrue(np.isfinite(stats['approximate_kl']))
        p.observe(obs);q=Policy(30,8).cuda();q.load_state_dict(p.state_dict())
        torch.testing.assert_close(p.distribution(p.normalize(obs)).loc,q.distribution(q.normalize(obs)).loc)


if __name__=='__main__':unittest.main()
