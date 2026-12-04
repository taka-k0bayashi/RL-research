import unittest
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor
from rl_lab.algorithms.risky_corridor_ppo import Policy,collect,advantages,loo,update


class CorridorPPOTests(unittest.TestCase):
    def test_conditional_singletons_and_loo(self):
        f=torch.tensor([1.,0.,1.]);base,valid=loo(f,torch.tensor([0,0,1]))
        torch.testing.assert_close(base,torch.tensor([0.,1.,0.]))
        self.assertEqual(valid.tolist(),[True,True,False])

    def test_terminal_mask_and_episode_cost_not_reward_injection(self):
        data=dict(active=torch.tensor([[True,True],[False,True]]),value=torch.zeros(2,2),
            reward=torch.tensor([[[.2,0.,1.],[.1,0.,0.]],[[0.,0.,0.],[.3,0.,0.]]]))
        goal,target,cost,weight=advantages(data,'R1',20.,0.)
        torch.testing.assert_close(goal,torch.tensor([[.2,.385],[0.,.3]]))
        torch.testing.assert_close(cost,torch.tensor([1.,-1.]));self.assertEqual(weight,20.)
        self.assertEqual(float(target[1,0]),0.)

    def test_update_changes_actor_and_remains_finite(self):
        threads=torch.get_num_threads();torch.set_num_threads(1)
        try:
            torch.manual_seed(3);policy=Policy();env=RiskyCorridor(5);env.horizon=8
            data=collect(policy,env);before=policy.actor[-1].weight.detach().clone()
            diagnostic,_=update(policy,torch.optim.Adam(policy.parameters(),lr=.001),data,'R1',20.,0.,epochs=1)
            self.assertGreater(float((before-policy.actor[-1].weight).norm()),0.)
            self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))
            self.assertGreaterEqual(diagnostic['gradient_norm'],0.)
        finally:torch.set_num_threads(threads)


if __name__=='__main__':unittest.main()
