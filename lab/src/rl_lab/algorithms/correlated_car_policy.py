"""History-conditional Gaussian exploration with a consistent PPO likelihood.

For state-independent sigma, z_t has mean mu(s_t)+rho*(z_prev-mu(s_prev))
and std sigma*sqrt(1-rho^2). The previous mean is re-evaluated at the current
parameters; treating its old residual as a fixed input would give a wrong score.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from rl_lab.algorithms.car_racing_ppo import Episode, Policy


class CurrentStateLayers(nn.Sequential):
    def forward(self, observation):
        return super().forward(observation[..., :16])


class CorrelatedPolicy(Policy):
    def __init__(self, rho=.99):
        if not 0 <= rho < 1:
            raise ValueError('rho must be in [0,1)')
        super().__init__(3)
        self.rho = rho
        self.actor = CurrentStateLayers(*self.actor.children())
        self.critic = CurrentStateLayers(*self.critic.children())

    def distribution(self, observations):
        if observations.shape[-1] != 36:
            raise ValueError('Need current state, previous state/latent and history flag')
        current = self.actor(observations[..., :16])
        previous = self.actor(observations[..., 16:32])
        flag = observations[..., 35:36]
        mean = current + self.rho * flag * (observations[..., 32:35] - previous)
        scale = self.log_std.clamp(-5, 2).exp() * torch.sqrt(1 - flag * self.rho ** 2)
        return Normal(mean, scale)


def collect_correlated(policy, environments, budget, deterministic=False, diagnostics=None):
    device = next(policy.parameters()).device
    episodes = [Episode() for _ in environments]
    observations = [np.r_[env.reset(), np.zeros(20)].astype(np.float32) for env in environments]
    active, used = list(range(len(environments))), 0
    with ThreadPoolExecutor(max_workers=len(environments)) as executor:
        while active and used < budget:
            selected = active[:budget - used]
            tensor = torch.as_tensor(np.stack([observations[i] for i in selected]), device=device)
            with torch.no_grad():
                distribution = policy.distribution(tensor)
                latent = distribution.mean if deterministic else distribution.sample()
                actions = policy.action(latent).cpu().numpy()
                logs = distribution.log_prob(latent).sum(-1).cpu().numpy()
                values = policy.critic(tensor).squeeze(-1).cpu().numpy()
                latents = latent.cpu().numpy()
            results = list(executor.map(lambda item: environments[item[0]].step(item[1]), zip(selected, actions)))
            for j, (i, result) in enumerate(zip(selected, results)):
                e = episodes[i]
                e.observations.append(observations[i].copy())
                e.latents.append(latents[j])
                e.log_probabilities.append(float(logs[j]))
                e.values.append(float(values[j]))
                r = result.reward
                e.rewards.append([r.objective, r.auxiliary, r.exclusion])
                e.speeds.append(result.speed)
                e.deviations.append(result.center_deviation)
                e.stationary.append(result.stationary)
                e.progress += result.progress
                observations[i] = np.r_[result.observation, observations[i][:16], latents[j], 1.].astype(np.float32)
                if result.terminated or result.truncated:
                    active.remove(i)
            used += len(selected)
    for i in active:
        episodes[i].budget_cutoff = True
    return [e for e in episodes if e.rewards], used
