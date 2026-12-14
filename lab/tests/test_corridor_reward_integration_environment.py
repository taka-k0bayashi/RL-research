import unittest
import torch
from studies.reward_design.risky_corridor.reward_integration.environment import danger_transition,IntegratedCorridor
from studies.reward_design.risky_corridor.sparse_shaping.environment import SparseCorridor


class IndependentCost(unittest.TestCase):
    def test_once_per_episode_and_repeated_entries(self):
        active=torch.tensor([True]); previous=torch.tensor([False]); ever=previous.clone()
        observed=[]
        for x in [.8,.9,.95,.5,.9]:
            previous,entry,first,ever=danger_transition(active,torch.tensor([x]),previous,ever,.8)
            observed.append((bool(entry),bool(first)))
        self.assertEqual(observed,[(False,False),(True,True),(False,False),(False,False),(True,False)])
        _,entry,first,_=danger_transition(~active,torch.tensor([1.2]),previous,ever,.8)
        self.assertFalse(bool(entry)); self.assertFalse(bool(first))

    def test_cost_is_nonterminal_and_can_coexist_with_success(self):
        cfg=dict(danger_boundary=.8,goal_distance=60.,disturbance_sigma=0.)
        env=IntegratedCorridor(1,0,cfg,'cpu'); env.reset(False)
        env.y[:]=.9; env._geometry()
        _,r,info=env.step(torch.zeros(1,2))
        self.assertEqual(float(r[0,2]),1.); self.assertTrue(bool(env.alive[0])); self.assertFalse(bool(info['failed'][0]))
        _,r,_=env.step(torch.zeros(1,2)); self.assertEqual(float(r[0,2]),0.)
        env.reset(False); env.x[:]=59.9; env.y[:]=.9; env.v[:]=2.; env._geometry()
        _,r,info=env.step(torch.zeros(1,2))
        self.assertEqual(r[0,[0,2]].tolist(),[1.,1.]); self.assertFalse(bool(info['failed'][0]))
        self.assertFalse(bool(env.alive[0]))

    def test_dynamics_and_pbrs_unchanged(self):
        cfg=dict(danger_boundary=.8,goal_distance=60.,disturbance_sigma=.8)
        a=IntegratedCorridor(5,9,cfg,'cpu'); b=SparseCorridor(5,9,'S2',cfg,'cpu')
        torch.testing.assert_close(a.reset(),b.reset(),atol=0,rtol=0)
        total=torch.zeros(5)
        for _ in range(128):
            action=a.controller()
            oa,ra,ia=a.step(action); ob,rb,ib=b.step(action)
            torch.testing.assert_close(oa,ob,atol=0,rtol=0)
            torch.testing.assert_close(ra[:,:2],rb[:,:2],atol=0,rtol=0)
            torch.testing.assert_close(ia['active'],ib['active'],atol=0,rtol=0)
            total+=ra[:,1]
        self.assertLess(float(total.abs().max()),2e-6)


if __name__=='__main__':unittest.main()
