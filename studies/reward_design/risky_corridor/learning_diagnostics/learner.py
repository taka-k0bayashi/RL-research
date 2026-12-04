"""Instrumented R0, preserving the historical PPO update and initialization."""
import torch
from torch import nn
from rl_lab.algorithms.risky_corridor_ppo import Policy


class DiagnosticPolicy(Policy):
    def __init__(self, critic_time=False):
        super().__init__()
        self.critic_time = critic_time
        if critic_time:
            previous = self.critic[0]
            # Keep the actor, initial value function and RNG identical across arms.
            with torch.random.fork_rng(devices=[]):
                layer = nn.Linear(10, 64)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:, :9].copy_(previous.weight)
                layer.bias.copy_(previous.bias)
            self.critic[0] = layer

    def value(self, obs, remaining):
        if self.critic_time:
            obs = torch.cat([obs, torch.full_like(obs[..., :1], remaining)], -1)
        return self.critic(obs).squeeze(-1)


@torch.no_grad()
def collect(policy, env):
    obs = env.reset()
    fields = ['obs', 'latent', 'logp', 'value', 'reward', 'active', 'speed', 'remaining']
    data = {key: [] for key in fields}
    for t in range(env.horizon):
        dist = policy.distribution(obs)
        latent = dist.sample()
        remaining = (env.horizon - t) / env.horizon
        value = policy.value(obs, remaining)
        new, reward, info = env.step(latent.tanh())
        values = [obs, latent, dist.log_prob(latent).sum(-1), value, reward,
                  info['active'], info['speed'], torch.full_like(value, remaining)]
        for key, val in zip(fields, values):
            data[key].append(val)
        obs = new
    return {key: torch.stack(val) for key, val in data.items()}


def signals(data, gae_lambda):
    active, values = data['active'], data['value']
    reward = data['reward'][:, :, 0]
    carry = torch.zeros_like(values[0])
    goal = torch.zeros_like(values)
    returns = torch.zeros_like(values)
    total = torch.zeros_like(carry)
    for t in range(len(values) - 1, -1, -1):
        next_value = values[t + 1] * active[t + 1] if t + 1 < len(values) else 0.
        carry = (reward[t] + next_value - values[t] + gae_lambda * carry) * active[t]
        goal[t] = carry
        total = (reward[t] + total) * active[t]
        returns[t] = total
    return goal, goal + values, returns


def update(policy, optimizer, data, gae_lambda=.95, epochs=4):
    goal, targets, returns = signals(data, gae_lambda)
    active = data['active']
    scale = goal[active].std().clamp_min(.01)
    obs = data['obs'][active]
    latent, old = data['latent'][active], data['logp'][active]
    a, target = goal[active], targets[active]
    remaining = data['remaining'][active]
    critic_obs = torch.cat([obs, remaining[:, None]], -1) if policy.critic_time else obs
    actor_params = [*policy.actor.parameters(), policy.log_std]
    stats = []
    with torch.no_grad():
        ret, val = returns[active], data['value'][active]
        variance = ret.var(unbiased=False)
        ev = 1 - (ret - val).var(unbiased=False) / variance.clamp_min(1e-12)
        summary = dict(explained_variance=float(ev), return_variance=float(variance),
                       value_bias=float((val-ret).mean()), value_rmse=float((val-ret).square().mean().sqrt()),
                       advantage_std=float(a.std()), mean_return=float(ret.mean()), mean_value=float(val.mean()))
        action = policy.actor(obs).tanh()
        speed = data['speed'][active]
        for band, (lo, hi) in enumerate([(0., 1.), (1., 2.), (2., 4.), (4., 7.)]):
            mask = (speed >= lo) & (speed < hi)
            for sign, sign_mask in [('accelerate', latent[:, 0] > 0), ('brake', latent[:, 0] <= 0)]:
                chosen = mask & sign_mask
                summary[f'band{band}_{sign}_count'] = int(chosen.sum())
                summary[f'band{band}_{sign}_advantage'] = float(a[chosen].mean()) if chosen.any() else 0.
            summary[f'band{band}_acceleration_mean'] = float(action[mask, 0].mean()) if mask.any() else 0.
            summary[f'band{band}_turn_mean'] = float(action[mask, 1].mean()) if mask.any() else 0.
        for i, name in enumerate(['acceleration', 'turn']):
            summary[f'{name}_log_std'] = float(policy.log_std[i])
            summary[f'{name}_effective_std'] = float(policy.log_std[i].clamp(-3, 1).exp())
    for _ in range(epochs):
        for ids in torch.randperm(len(a), device=a.device).split(1024):
            dist = policy.distribution(obs[ids])
            logp = dist.log_prob(latent[ids]).sum(-1)
            ratio = (logp - old[ids]).exp()
            lg = -torch.minimum(ratio*a[ids], ratio.clamp(.8, 1.2)*a[ids]).mean()/scale
            critic = .5*(policy.critic(critic_obs[ids]).squeeze(-1)-target[ids]).square().mean()
            optimizer.zero_grad()
            (lg+critic-.001*dist.entropy().sum(-1).mean()).backward()
            actor_norm = torch.stack([p.grad.square().sum() for p in actor_params]).sum().sqrt()
            critic_norm = torch.stack([p.grad.square().sum() for p in policy.critic.parameters()]).sum().sqrt()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                stats.append(torch.stack([((ratio-1)-(logp-old[ids])).mean(),
                                          ((ratio-1).abs()>.2).float().mean(), grad, actor_norm, critic_norm]))
    summary.update(zip(['kl', 'clip_fraction', 'gradient_norm', 'actor_grad_norm', 'critic_grad_norm'],
                       torch.stack(stats).mean(0).cpu().tolist()))
    return summary
