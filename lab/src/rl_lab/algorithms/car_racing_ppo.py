"""Episode-cohort PPO for the four CarRacing reward experiments."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from rl_lab.envs.car_racing_state import CarRacingStateEnvironment


class Policy(nn.Module):
    def __init__(self, action_dim=3):
        super().__init__()
        if action_dim not in (2, 3):
            raise ValueError("Expected two or three policy controls")
        self.action_dim = action_dim
        self.actor = nn.Sequential(nn.Linear(16, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, action_dim))
        self.critic = nn.Sequential(nn.Linear(16, 64), nn.Tanh(),
                                    nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, np.sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.0)

    def distribution(self, observations):
        return Normal(self.actor(observations), self.log_std.clamp(-5, 2).exp())

    @staticmethod
    def action(latent):
        bounded = latent.tanh()
        if latent.shape[-1] == 2:
            throttle = bounded[..., 1:2]
            return torch.cat((bounded[..., :1], throttle.clamp_min(0), (-throttle).clamp_min(0)), dim=-1)
        return torch.cat((bounded[..., :1], (bounded[..., 1:] + 1) / 2), dim=-1)

    def entropy(self, observations):
        """Reparameterized entropy in bounded independent control coordinates.

        For 2D control these coordinates are steer/throttle, not a singular
        three-dimensional gas/brake distribution. Constants affect logging only.
        """
        distribution = self.distribution(observations)
        latent = distribution.rsample()
        jacobian = (2 * (np.log(2) - latent - nn.functional.softplus(-2 * latent))).sum(-1)
        scale = -2 * np.log(2) if self.action_dim == 3 else 0.
        return distribution.entropy().sum(-1) + jacobian + scale

    def log_probability(self, observations, latent):
        # A fixed bijective action transform cancels from the PPO density ratio.
        return self.distribution(observations).log_prob(latent).sum(-1)


@dataclass
class Episode:
    observations: list = field(default_factory=list)
    latents: list = field(default_factory=list)
    log_probabilities: list = field(default_factory=list)
    values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    speeds: list = field(default_factory=list)
    deviations: list = field(default_factory=list)
    stationary: list = field(default_factory=list)
    progress: float = 0.0
    budget_cutoff: bool = False

    def metrics(self, horizon):
        g, h, f = np.asarray(self.rewards).sum(0)
        return {
            "progress": self.progress, "objective": float(g),
            "mean_speed": float(np.mean(self.speeds)),
            "failure_rate": float(f),
            "stationary_rate": float(np.mean(self.stationary)),
            "center_deviation": float(np.mean(self.deviations)),
            "auxiliary_reward": float(h / horizon),
            "length": len(self.rewards), "budget_cutoff": self.budget_cutoff,
        }


def collect(policy, environments, budget, deterministic=False, diagnostics=None):
    """Finish one episode per environment; cut only at the global step budget."""
    device = next(policy.parameters()).device
    episodes = [Episode() for _ in environments]
    observations = [env.reset() for env in environments]
    active = list(range(len(environments)))
    used = 0
    diagnostic_actions, diagnostic_means, diagnostic_entropy = [], [], []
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
                if diagnostics is not None:
                    diagnostic_actions.append(actions.copy())
                    diagnostic_means.append(policy.action(distribution.mean).cpu().numpy())
                    # Exact tanh Jacobian evaluated at the existing rollout samples.
                    # No new samples or RNG changes are introduced by diagnostics.
                    jacobian = (2 * (np.log(2) - latent - nn.functional.softplus(-2 * latent))).sum(-1)
                    log_scale = -2 * np.log(2) if policy.action_dim == 3 else 0.
                    entropy = -distribution.log_prob(latent).sum(-1) + jacobian + log_scale
                    diagnostic_entropy.extend(entropy.cpu().tolist())
                latent = latent.cpu().numpy()
            results = list(executor.map(lambda pair: environments[pair[0]].step(pair[1]),
                                        zip(selected, actions)))
            for j, (i, result) in enumerate(zip(selected, results)):
                episode = episodes[i]
                episode.observations.append(observations[i])
                episode.latents.append(latent[j])
                episode.log_probabilities.append(logs[j])
                episode.values.append(values[j])
                r = result.reward
                episode.rewards.append([r.objective, r.auxiliary, r.exclusion])
                episode.speeds.append(result.speed)
                episode.deviations.append(result.center_deviation)
                episode.stationary.append(result.stationary)
                episode.progress += result.progress
                observations[i] = result.observation
                if result.terminated or result.truncated:
                    active.remove(i)
            used += len(selected)
    for i in active:
        episodes[i].budget_cutoff = True
    if diagnostics is not None and diagnostic_actions:
        actions = np.concatenate(diagnostic_actions)
        means = np.concatenate(diagnostic_means)
        for j, name in enumerate(("steer", "gas", "brake")):
            diagnostics[f"action_mean/{name}"] = float(actions[:, j].mean())
            diagnostics[f"action_std/{name}"] = float(actions[:, j].std())
            diagnostics[f"action_at_latent_mean/{name}"] = float(means[:, j].mean())
        for j, name in enumerate(("steer", "throttle") if policy.action_dim == 2 else ("steer", "gas", "brake")):
            diagnostics[f"latent_std/{name}"] = float(policy.log_std.detach().clamp(-5, 2).exp()[j])
        diagnostics["policy_entropy"] = float(np.mean(diagnostic_entropy))
        diagnostics["latent_entropy"] = float(distribution.entropy().sum(-1).mean())
        diagnostics["gas_brake_overlap_rate"] = float(np.mean((actions[:, 1] > .1) & (actions[:, 2] > .1)))
    return [e for e in episodes if e.rewards], used


def conditional_corrections(episodes, horizon, boundaries):
    metrics = [episode.metrics(horizon) for episode in episodes]
    speeds = np.asarray([m["mean_speed"] for m in metrics])
    h = np.asarray([m["auxiliary_reward"] for m in metrics])
    f = np.asarray([m["failure_rate"] for m in metrics])
    groups = np.digitize(speeds, boundaries)
    h_baseline, f_baseline = np.zeros(len(episodes)), np.zeros(len(episodes))
    eligible = np.asarray([not e.budget_cutoff for e in episodes])
    for group in range(3):
        members = np.flatnonzero((groups == group) & eligible)
        if len(members) >= 2:
            h_baseline[members] = (h[members].sum() - h[members]) / (len(members) - 1)
            f_baseline[members] = (f[members].sum() - f[members]) / (len(members) - 1)
    return h_baseline, f_baseline, groups


def prepare_batch(episodes, method, alpha, penalty, horizon, boundaries, gae_lambda):
    if method == "E":
        penalty = 0.
    elif method == "F":
        alpha = 0.
    h_base, f_base, groups = conditional_corrections(episodes, horizon, boundaries)
    fields = {name: [] for name in ("observations", "latents", "logs", "advantages", "returns")}
    for i, episode in enumerate(episodes):
        components = np.asarray(episode.rewards, dtype=np.float64)
        rewards = components[:, 0].copy()
        if method not in {"A", "A1", "A2", "A3"}:
            rewards += alpha * components[:, 1] / horizon - penalty * components[:, 2]
        values = np.asarray(episode.values)
        # Finite horizon and failure are terminal: no bootstrap beyond either.
        deltas = rewards + np.r_[values[1:], 0.] - values
        advantages = np.zeros(len(rewards))
        carry = 0.
        for t in reversed(range(len(rewards))):
            carry = deltas[t] + gae_lambda * carry
            advantages[t] = carry
        fields["returns"].extend(advantages + values)
        # Episode-level return adjustment, propagated once as an Actor advantage.
        # It is never added to every timestep's environment reward or critic target.
        correction = penalty * f_base[i] if method in {"C", "D"} else 0.
        if method == "D":
            correction -= alpha * h_base[i]
        fields["advantages"].extend(advantages + correction)
        fields["observations"].extend(episode.observations)
        fields["latents"].extend(episode.latents)
        fields["logs"].extend(episode.log_probabilities)
    return {name: np.asarray(value, dtype=np.float32) for name, value in fields.items()}, groups


def update(policy, optimizer, batch, epochs=10, minibatch_size=256, clip=0.2, diagnostics=None, entropy_coef=0.):
    device = next(policy.parameters()).device
    tensors = {key: torch.as_tensor(value, device=device) for key, value in batch.items()}
    count = len(batch["logs"])
    losses = []
    diagnostic_kl, diagnostic_clips, diagnostic_grads = [], [], []
    # Do not normalize advantages: preserve the intended component scales.
    for _ in range(epochs):
        for indices in torch.randperm(count, device=device).split(minibatch_size):
            obs = tensors["observations"][indices]
            logp = policy.log_probability(obs, tensors["latents"][indices])
            ratio = (logp - tensors["logs"][indices]).exp()
            advantage = tensors["advantages"][indices]
            actor = -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)
            critic = (policy.critic(obs).squeeze(-1) - tensors["returns"][indices]).square()
            # One contribution per executed action. Do not divide each trajectory
            # by its own length (which would change failure-time incentives).
            loss = (actor + 0.5 * critic).mean()
            if entropy_coef:
                loss = loss - entropy_coef * policy.entropy(obs).mean()
            optimizer.zero_grad()
            loss.backward()
            if diagnostics is not None:
                with torch.no_grad():
                    log_ratio = logp - tensors["logs"][indices]
                    diagnostic_kl.append(float(((ratio - 1) - log_ratio).mean()))
                    diagnostic_clips.append(float(((ratio - 1).abs() > clip).float().mean()))
                    actor_parameters = [*policy.actor.parameters(), policy.log_std]
                    squared = sum(float(p.grad.square().sum()) for p in actor_parameters if p.grad is not None)
                    diagnostic_grads.append(np.sqrt(squared))
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            losses.append(float(loss.detach()))
    if diagnostics is not None:
        diagnostics["policy_kl"] = float(np.mean(diagnostic_kl))
        diagnostics["clip_fraction"] = float(np.mean(diagnostic_clips))
        diagnostics["actor_grad_norm"] = float(np.mean(diagnostic_grads))
        diagnostics["advantage_std"] = float(np.std(batch["advantages"]))
    return float(np.mean(losses))


def summarize(episodes, horizon, boundaries):
    metrics = [e.metrics(horizon) for e in episodes]
    result = {key: float(np.mean([m[key] for m in metrics]))
              for key in metrics[0] if key != "budget_cutoff"}
    groups = np.digitize([m["mean_speed"] for m in metrics], boundaries)
    for group, name in enumerate(("low", "medium", "high")):
        members = [m for m, g in zip(metrics, groups) if g == group]
        result[f"conditional_failure_rate/{name}"] = (
            float(np.mean([m["failure_rate"] for m in members])) if members else None
        )
        result[f"speed_group_count/{name}"] = len(members)
    return result
