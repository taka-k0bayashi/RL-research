import copy
import unittest
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor
from studies.reward_design.risky_corridor.learning_diagnostics.learner import DiagnosticPolicy, collect, update as reference
from studies.reward_design.risky_corridor.penalty_retest.learner import update, failure_signal, projection


CONFIG = dict(gae_lambda=.95, epochs=1, failure_penalty=20., speed_boundaries=[.5,1.5,3.],
              dual_learning_rate=.1, failure_constraint=.05)


class PenaltyTests(unittest.TestCase):
    def setUp(self):
        self.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_projection_removes_negative_dot(self):
        g=[torch.tensor([1.,0.])];h=[torch.tensor([-2.,3.])]
        torch.testing.assert_close(projection(g,h)[0],torch.tensor([0.,3.]))
        torch.testing.assert_close(projection([torch.zeros(2)],h)[0],h[0])

    def test_singletons_and_conditional_residuals(self):
        data=dict(reward=torch.zeros(2,5,3),active=torch.ones(2,5,dtype=torch.bool),speed=torch.ones(2,5))
        data['reward'][0,:,2]=torch.tensor([1.,0.,1.,0.,1.])
        cost, fraction=failure_signal(data,'R2',CONFIG['speed_boundaries'])
        self.assertEqual(fraction,1.)
        torch.testing.assert_close(cost,torch.zeros(5))
        cost,_=failure_signal(data,'R1',CONFIG['speed_boundaries'])
        self.assertAlmostEqual(float(cost.sum()),0.)

    def parity(self,device):
        torch.manual_seed(71)
        policy=DiagnosticPolicy(True).to(device);other=copy.deepcopy(policy)
        env=RiskyCorridor(5,device,0);env.horizon=8;data=collect(policy,env)
        torch.manual_seed(72)
        reference(policy,torch.optim.Adam(policy.parameters(),lr=.0003),data,.95,1)
        torch.manual_seed(72)
        update(other,torch.optim.Adam(other.parameters(),lr=.0003),data,'R0',CONFIG)
        for a,b in zip(policy.parameters(),other.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_r0_parity_cpu(self):
        self.parity('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_r0_parity_cuda(self):
        self.parity('cuda:0')

    def test_all_penalty_updates_and_standard_terminal_cost(self):
        for method in ['R1','PPO_standard','R2','R3','R4']:
            torch.manual_seed(8);policy=DiagnosticPolicy(True)
            env=RiskyCorridor(10,seed=7);env.horizon=8;data=collect(policy,env)
            # A recorded terminal failure, with following slots masked, checks both reductions.
            data['reward'][3,0,2]=1.
            data['reward'][4:,0]=0.;data['active'][4:,0]=False
            original=data['reward'].clone()
            stats,dual=update(policy,torch.optim.Adam(policy.parameters(),lr=.0003),data,method,CONFIG)
            torch.testing.assert_close(data['reward'],original)
            self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))
            self.assertGreater(stats['actor_grad_norm'],0.)
            self.assertGreaterEqual(dual,0.)
            if method=='R4':self.assertAlmostEqual(dual,.005,places=6)


if __name__=='__main__':unittest.main()
