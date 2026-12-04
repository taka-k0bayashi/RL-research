import unittest
import torch
from rl_lab.algorithms.risky_corridor_ppo import Policy, collect as original_collect, update as original_update
from rl_lab.envs.risky_corridor import RiskyCorridor
from studies.reward_design.risky_corridor.learning_diagnostics.learner import DiagnosticPolicy, collect, signals, update


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_time_input_preserves_actor_rng_and_initial_values(self):
        torch.manual_seed(4)
        plain = DiagnosticPolicy(False)
        rng = torch.get_rng_state()
        torch.manual_seed(4)
        timed = DiagnosticPolicy(True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        obs = torch.randn(7, 9)
        torch.testing.assert_close(plain.actor(obs), timed.actor(obs), rtol=0, atol=0)
        torch.testing.assert_close(plain.value(obs, .3), timed.value(obs, .3))
        with torch.no_grad():
            timed.critic[0].weight[:, 9].fill_(1)
        self.assertFalse(torch.allclose(timed.value(obs, .3), timed.value(obs, .9)))

    def test_lambda_one_is_masked_monte_carlo(self):
        d = dict(active=torch.tensor([[True, True], [False, True]]),
                 value=torch.tensor([[.4, .7], [2., .2]]),
                 reward=torch.tensor([[[.2, 0., 0.], [.1, 0., 0.]], [[0., 0., 0.], [.3, 0., 0.]]]))
        a, target, ret = signals(d, 1.)
        torch.testing.assert_close(ret, torch.tensor([[.2, .4], [0., .3]]))
        torch.testing.assert_close(target[d['active']], ret[d['active']])
        self.assertEqual(float(a[1, 0]), 0.)

    def compare_historical_update(self, device):
        torch.manual_seed(9)
        old = Policy().to(device)
        new = DiagnosticPolicy(False).to(device)
        new.load_state_dict(old.state_dict())
        env0, env1 = RiskyCorridor(5, device=device, seed=4), RiskyCorridor(5, device=device, seed=4)
        env0.horizon = env1.horizon = 8
        torch.manual_seed(33)
        a = original_collect(old, env0)
        torch.manual_seed(33)
        b = collect(new, env1)
        for k in ['obs', 'latent', 'logp', 'value', 'reward', 'active']:
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
        torch.manual_seed(44)
        original_update(old, torch.optim.Adam(old.parameters(), lr=.0003), a, 'R0', 20., 0., epochs=2)
        torch.manual_seed(44)
        update(new, torch.optim.Adam(new.parameters(), lr=.0003), b, .95, epochs=2)
        for x, y in zip(old.parameters(), new.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_p00_matches_historical_update(self):
        self.compare_historical_update('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_p00_matches_historical_update_cuda(self):
        self.compare_historical_update('cuda:0')


if __name__ == '__main__':
    unittest.main()
