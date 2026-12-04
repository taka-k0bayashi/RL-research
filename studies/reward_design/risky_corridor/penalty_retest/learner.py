"""Matched trajectory-cost PPO controls, plus conventional combined-reward PPO."""
import torch
from rl_lab.algorithms.risky_corridor_ppo import loo
from studies.reward_design.risky_corridor.learning_diagnostics.learner import signals


def failure_signal(data, method, boundaries):
    failure = data['reward'][:, :, 2].sum(0)
    if method == 'R2':
        speed = data['speed'].sum(0)/data['active'].sum(0).clamp_min(1)
        band = torch.bucketize(speed, torch.tensor(boundaries, device=speed.device))
        course = torch.arange(len(speed), device=speed.device) % 5
        base, valid = loo(failure, band*5+course)
        return (failure-base)*valid, float((~valid).float().mean())
    baseline, _ = loo(failure)
    return failure-baseline, 0.


def projection(goal, exclusion):
    dot = sum((x*y).sum() for x, y in zip(goal, exclusion))
    norm = sum(x.square().sum() for x in goal)
    coefficient = dot.clamp_max(0)/norm.clamp_min(1e-20)
    return [y-coefficient*x for x, y in zip(goal, exclusion)]


def update(policy, optimizer, data, method, config, dual=0.):
    cost, singleton = failure_signal(data, method, config['speed_boundaries'])
    used = data
    if method == 'PPO_standard':
        used = dict(data, reward=data['reward'].clone())
        used['reward'][:, :, 0] -= config['failure_penalty']*used['reward'][:, :, 2]
    goal, targets, returns = signals(used, config['gae_lambda'])
    weight = 0. if method in ['R0', 'PPO_standard'] else (dual if method == 'R4' else config['failure_penalty'])
    active = data['active']
    scale = goal[active].std().clamp_min(.01)
    obs, latent, old = data['obs'][active], data['latent'][active], data['logp'][active]
    advantage, target = goal[active], targets[active]
    critic_obs = torch.cat([obs, data['remaining'][active][:, None]], -1) if policy.critic_time else obs
    c = cost.expand_as(goal)[active]
    actor = [*policy.actor.parameters(), policy.log_std]
    stats = []
    for _ in range(config['epochs']):
        for ids in torch.randperm(len(advantage), device=obs.device).split(1024):
            dist = policy.distribution(obs[ids])
            logp = dist.log_prob(latent[ids]).sum(-1)
            ratio = (logp-old[ids]).exp()
            clipped = ratio.clamp(.8, 1.2)
            lg = -torch.minimum(ratio*advantage[ids], clipped*advantage[ids]).mean()/scale
            lc = -torch.minimum(ratio*(-c[ids]), clipped*(-c[ids])).mean()/scale
            critic = .5*(policy.critic(critic_obs[ids]).squeeze(-1)-target[ids]).square().mean()
            entropy = dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            if method == 'R3':
                gg = torch.autograd.grad(lg, actor, retain_graph=True)
                ge = torch.autograd.grad(lc, actor, retain_graph=True)
                projected = projection(gg, ge)
                (critic-.001*entropy).backward()
                for p, g, h in zip(actor, gg, projected):
                    p.grad = (p.grad if p.grad is not None else 0)+g+weight*h
            else:
                (lg+weight*lc+critic-.001*entropy).backward()
            an = torch.stack([p.grad.square().sum() for p in actor]).sum().sqrt()
            cn = torch.stack([p.grad.square().sum() for p in policy.critic.parameters()]).sum().sqrt()
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                stats.append(torch.stack([((ratio-1)-(logp-old[ids])).mean(),
                                          ((ratio-1).abs()>.2).float().mean(), norm, an, cn]))
    if method == 'R4':
        dual = max(0., dual+config['dual_learning_rate']*(float(data['reward'][:, :, 2].sum(0).mean())-config['failure_constraint']))
    with torch.no_grad():
        ret, val = returns[active], data['value'][active]
        result = dict(explained_variance=float(1-(ret-val).var(unbiased=False)/ret.var(unbiased=False).clamp_min(1e-12)),
                      value_bias=float((val-ret).mean()), value_rmse=float((val-ret).square().mean().sqrt()),
                      singleton_fraction=singleton, advantage_std=float(advantage.std()),
                      acceleration_log_std=float(policy.log_std[0]), turn_log_std=float(policy.log_std[1]), dual=dual)
    result.update(zip(['kl', 'clip_fraction', 'gradient_norm', 'actor_grad_norm', 'critic_grad_norm'],
                      torch.stack(stats).mean(0).cpu().tolist()))
    return result, dual
