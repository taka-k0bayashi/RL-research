import unittest
import numpy as np
import torch
from rl_lab.envs import make_environment
from studies.reward_design.locomotion2d.efficiency_transfer.environment import MeasuredA2
from studies.reward_design.locomotion2d.efficiency_transfer.learner import weights,restore
from studies.reward_design.locomotion2d.efficiency_transfer.run_experiment import source
from rl_lab.algorithms.locomotion_ppo import Policy
from studies.reward_design.locomotion2d.early_termination.learner import terminal_tail


class EfficiencyTest(unittest.TestCase):
    def test_substep_meter_does_not_change_physics(self):
        a=make_environment('a2_2d');b=MeasuredA2({});rng=np.random.default_rng(5)
        try:
            np.testing.assert_array_equal(a.reset(7),b.reset(7))
            for _ in range(100):
                action=rng.normal(size=8);x=a.step_detailed(action);y=b.step_detailed(action)
                np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1:4],y[1:4]);self.assertEqual(x[4]['raw_reward_terms'],y[4]['raw_reward_terms'])
                self.assertTrue((y[4]['substep_energy']>=0).all())
                np.testing.assert_allclose(y[4]['substep_energy'].sum(0),[y[4]['motor_torque_square'],y[4]['mechanical_abs_work']])
                # Last motor command squared matches the original reward term.
                self.assertAlmostEqual(y[4]['substep_energy'][-1,0]/.005,y[4]['raw_reward_terms']['torques'])
        finally:a.close();b.close()

    def test_weights_and_return_identity(self):
        self.assertEqual(weights('C1')['dof_acc'],0.)
        self.assertEqual(weights('C5')['torques'],0.)
        self.assertEqual(weights('D0')['torques'],0.)
        self.assertAlmostEqual(weights('D2')['torques'],weights('D1')['torques']*.1)
        gamma=.99;cost=.02917721816292181;T=500
        for length in [1,38,127,499,500]:
            b1=cost*sum(gamma**t for t in range(length));b2=-gamma**(length-1)*terminal_tail(cost,gamma,T-length)
            self.assertAlmostEqual(b1-b2,cost*sum(gamma**t for t in range(T)))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA restore required; no CPU fallback')
    def test_full_network_normalizer_optimizer_and_rng_restore(self):
        torch.set_num_threads(1);p=Policy(30,8).cuda();opt=torch.optim.Adam(p.parameters(),lr=.0003,eps=1e-5)
        saved=restore(p,opt,source(0))
        for k,v in p.state_dict().items():torch.testing.assert_close(v.cpu(),saved['policy'][k])
        self.assertEqual(len(opt.state),len(saved['optimizer']['state']))
        self.assertTrue(torch.equal(torch.get_rng_state(),saved['torch_rng']))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(),saved['cuda_rng']))


if __name__=='__main__':unittest.main()
