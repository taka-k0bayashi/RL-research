import unittest

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy, collect
from rl_lab.algorithms.correlated_car_policy import CorrelatedPolicy, collect_correlated
from rl_lab.envs.car_racing_state import CarRacingStateEnvironment


class CorrelatedLikelihoodTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_zero_correlation_reproduces_original_rollout(self):
        torch.manual_seed(5)
        original = Policy().to('cuda')
        correlated = CorrelatedPolicy(0.).to('cuda')
        correlated.load_state_dict(original.state_dict())
        envs = [CarRacingStateEnvironment(horizon=4) for _ in range(2)]
        try:
            torch.manual_seed(700)
            plain, _ = collect(original, envs, 8)
            torch.manual_seed(700)
            history, _ = collect_correlated(correlated, envs, 8)
            for a, b in zip(plain, history):
                np.testing.assert_allclose(a.observations, np.asarray(b.observations)[:, :16], atol=1e-6)
                np.testing.assert_allclose(a.latents, b.latents, atol=1e-6)
                np.testing.assert_allclose(a.log_probabilities, b.log_probabilities, atol=1e-6)
        finally:
            for env in envs:
                env.close()

    def test_zero_correlation_matches_original_density_and_gradient(self):
        torch.manual_seed(0)
        original = Policy()
        correlated = CorrelatedPolicy(0.)
        correlated.load_state_dict(original.state_dict())
        observations = torch.randn(4, 16)
        augmented = torch.cat((observations, torch.randn(4, 19), torch.ones(4, 1)), dim=-1)
        latent = torch.randn(4, 3)
        np.testing.assert_allclose(original.log_probability(observations, latent).detach(),
                                   correlated.log_probability(augmented, latent).detach(), atol=1e-6)
        g = torch.autograd.grad(original.log_probability(observations, latent).sum(), original.actor[-1].bias)[0]
        h = torch.autograd.grad(correlated.log_probability(augmented, latent).sum(), correlated.actor[-1].bias)[0]
        torch.testing.assert_close(g, h)

    def test_score_differentiates_previous_mean_and_reset_has_full_variance(self):
        rho = .9
        policy = CorrelatedPolicy(rho)
        observation = torch.zeros(1, 36)
        observation[:, 32:35] = torch.tensor([.2, .1, -.1])
        observation[:, 35] = 1
        latent = torch.tensor([[.4, -.2, .3]])
        density = policy.distribution(observation)
        score = torch.autograd.grad(density.log_prob(latent).sum(), policy.actor[-1].bias)[0]
        expected = ((1-rho) * (latent - rho * observation[:, 32:35]) /
                    (policy.log_std.exp().square() * (1-rho*rho))).squeeze(0)
        torch.testing.assert_close(score, expected)
        observation[:, 35] = 0
        torch.testing.assert_close(policy.distribution(observation).stddev.squeeze(0), policy.log_std.exp())


if __name__ == '__main__':
    unittest.main()
