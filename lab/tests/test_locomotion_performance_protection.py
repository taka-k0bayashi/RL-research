import unittest
import torch
from studies.reward_design.locomotion2d.performance_protection.learner import feasible, margin_weight, dual_step, RewardView


class PerformanceProtectionTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA rollback test')
    def test_repeated_adam_rollback_does_not_mutate_anchor(self):
        from studies.reward_design.locomotion2d.performance_protection.learner import snapshot,load
        from studies.reward_design.locomotion2d.efficiency_transfer.verify_results import equal
        torch.set_num_threads(1)
        p=torch.nn.Linear(2,1).cuda();opt=torch.optim.Adam(p.parameters(),lr=.001)
        def step():
            opt.zero_grad();p(torch.ones(3,2,device='cuda')).square().mean().backward();opt.step()
        step();anchor=snapshot(p,opt)
        expected={k:v.clone() for k,v in anchor['policy'].items()}
        expected_optimizer=__import__('copy').deepcopy(anchor['optimizer'])
        for _ in range(2):
            load(p,opt,anchor);step()
            equal(anchor['policy'],expected);equal(anchor['optimizer'],expected_optimizer)
        load(p,opt,anchor)
        equal(snapshot(p,opt),anchor)

    def test_constraints_and_feedback(self):
        rules = dict(success_min=.95, fall_max=.05, dual_goal_rate=5., dual_fall_rate=1.)
        good = dict(success=.96, fall_rate=.04, goal_fraction=.9)
        self.assertTrue(feasible(good, .88, rules))
        self.assertFalse(feasible(dict(good, success=.94), .88, rules))
        self.assertFalse(feasible(dict(good, fall_rate=.06), .88, rules))
        self.assertFalse(feasible(good, .91, rules))
        self.assertEqual(margin_weight(.88, .92, .88), 0.)
        self.assertAlmostEqual(margin_weight(.90, .92, .88), .15)
        self.assertEqual(margin_weight(1., .92, .88), .3)
        nu, safety = dual_step(1., 0., dict(goal_fraction=.8, fall_rate=.2), .9, rules)
        self.assertAlmostEqual(nu, 1.5); self.assertAlmostEqual(safety, .15)

    def test_reward_uses_physical_fall_only_and_original_scales(self):
        class Robot:
            reward_weights = dict(torques=-.0002, dof_acc=-.00000025, action_rate=-.01)
        class Env:
            robot = Robot(); control_dt = .02
            def step_detailed(self, action):
                return None, -999., bool(action), not bool(action), dict(raw_reward_terms=dict(
                    tracking_lin_vel=1., torques=100., dof_acc=1000., action_rate=2.))
        wrapper = RewardView(Env(), [2., .3, 4., False])
        expected = 2*.02-.3*(.0002*100+.00000025*1000+.01*2)*.02
        self.assertAlmostEqual(wrapper.step_detailed(0)[1], expected)
        self.assertAlmostEqual(wrapper.step_detailed(1)[1], expected-4.)


if __name__ == '__main__': unittest.main()
