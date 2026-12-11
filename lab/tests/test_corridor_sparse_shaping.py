import unittest
import torch
from studies.reward_design.risky_corridor.sparse_shaping.environment import components,SparseCorridor
from studies.reward_design.risky_corridor.sparse_shaping.run_experiment import HERE
from studies.reward_design.risky_corridor.auxiliary_rewards import learner
import tomllib


class SparseShaping(unittest.TestCase):
    def test_success_failure_timeout_and_single_success(self):
        before=torch.tensor([59.,59.,30.,60.]);after=torch.tensor([61.,61.,40.,60.])
        active=torch.tensor([True,True,True,False]);failed=torch.tensor([False,True,False,False])
        r,success,terminal,_,post=components(after-before,before,after,active,failed,True,torch.zeros(4),'S2')
        self.assertEqual(success.tolist(),[True,False,False,False])
        self.assertEqual(terminal.tolist(),[True,True,True,False])
        self.assertEqual(float(post.sum()),0.)
        self.assertEqual(float(r[:,0].sum()),1.)

    def test_pbrs_telescopes_on_goal_failure_and_timeout(self):
        for positions,failed in [([0.,20.,40.,61.],False),([0.,20.,40.],True),([0.,20.,40.],False)]:
            total=0.
            for i in range(len(positions)-1):
                last=i==len(positions)-2
                before=torch.tensor([positions[i]],dtype=torch.float64);after=torch.tensor([positions[i+1]],dtype=torch.float64)
                r,_,_,_,_=components(after-before,before,after,torch.tensor([True]),torch.tensor([failed and last]),last,torch.zeros(1),'S2')
                total+=float(r[0,1])
            self.assertAlmostEqual(total,0.,places=12)
        r,*_=components(torch.tensor([40.]),torch.tensor([0.]),torch.tensor([40.]),torch.tensor([True]),torch.tensor([False]),True,torch.zeros(1),'S1')
        self.assertAlmostEqual(float(r[0,1]),2/3,places=6)

    def test_value_shift_leaves_td_and_gae_unchanged(self):
        goal=torch.tensor([[0.],[0.],[1.]],dtype=torch.float64)
        phi=torch.tensor([[0.],[.3],[.8]],dtype=torch.float64)
        next_phi=torch.tensor([[.3],[.8],[0.]],dtype=torch.float64)
        value=torch.tensor([[.4],[.5],[.7]],dtype=torch.float64);active=torch.ones_like(goal,dtype=torch.bool)
        original=learner.gae(goal,value,active,.95)[0]
        for alpha in [.5,2.]:
            shaped=learner.gae(goal+alpha*(next_phi-phi),value-alpha*phi,active,.95)[0]
            torch.testing.assert_close(original,shaped,atol=1e-12,rtol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_actual_cuda_update_and_terminal_reward_identity(self):
        torch.set_num_threads(1);torch.manual_seed(30)
        cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['epochs']=1
        env=SparseCorridor(128,30,'S2',cfg);policy=learner.AuxiliaryPolicy().cuda()
        data=learner.collect(policy,env);totals=data['reward'].sum(0)
        self.assertLess(float(totals[:,1].abs().max()),2e-6)
        self.assertTrue(bool(((totals[:,0]==0)|(totals[:,0]==1)).all()))
        self.assertTrue(bool((totals[:,0]+totals[:,2]<=1).all()))
        actor=torch.optim.Adam(learner.prior.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam([*policy.critic.parameters(),*policy.auxiliary_critic.parameters()],lr=cfg['learning_rate'])
        _,delta=learner.update(policy,actor,critic,data,.5,cfg)
        self.assertTrue(bool(torch.isfinite(delta).all()));self.assertGreater(float(delta.norm()),0.)
        self.assertGreater(torch.cuda.memory_allocated(),0)


if __name__=='__main__':unittest.main()
