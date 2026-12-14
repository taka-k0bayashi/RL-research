"""Actor-only auxiliary horizon; Critic targets remain fixed at lambda=.95."""
import torch
from studies.reward_design.risky_corridor.pbrs_control import learner as prior

Policy = prior.Policy
collect = prior.collect
base = prior.base


def signals(data, cfg, auxiliary_lambda=.95, zero_value=False):
    ag, tg, _ = base.gae(data['reward'][:, :, 0], data['vg'], data['active'], cfg['gae_lambda'])
    value = torch.zeros_like(data['vh']) if zero_value else data['vh']
    ah, _, _ = base.gae(data['reward'][:, :, 1], value, data['active'], auxiliary_lambda)
    # Actor lambda never changes this learning target.
    _, th, _ = base.gae(data['reward'][:, :, 1], data['vh'], data['active'], cfg['auxiliary_target_lambda'])
    return dict(ag=ag, ah=ah, tg=tg, th=th)


def remove_now(method, completed, success, ratio, cfg):
    if method == 'D0':
        return False
    if method == 'D1':
        return completed >= 40
    if completed < cfg['decision_interval'] or completed % cfg['decision_interval']:
        return False
    small = ratio <= cfg['gradient_ratio_threshold']
    return {'D2': success >= .2, 'D3': success >= .8, 'D4': small, 'D5': success >= .2 and small}[method]


def update(policy, optimizers, data, cfg, alpha, auxiliary_lambda=.95, zero_value=False):
    sig = signals(data, cfg, auxiliary_lambda, zero_value)
    mask = data['active']; obs = data['obs'][mask]; latent = data['latent'][mask]; old = data['logp'][mask]
    gx = prior.critic_input(obs, data['remaining'][mask], data['position'][mask], False)
    a = (sig['ag'] + alpha * sig['ah'])[mask]; scale = a.std().clamp_min(.01)
    g = sig['tg'][mask]; h = sig['th'][mask]
    params = base.actor_parameters(policy); before = base.flatten(params).clone(); stats = []
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a), device=a.device).split(cfg['minibatch_size']):
            dist = policy.distribution(obs[ids]); logp = dist.log_prob(latent[ids]).sum(-1); ratio = (logp-old[ids]).exp()
            objective = base.old.surrogate(ratio, a[ids], cfg['ppo_clip']).mean()/scale
            gl = .5*(policy.critic(gx[ids]).squeeze(-1)-g[ids]).square().mean()
            hl = .5*(policy.auxiliary_critic(gx[ids]).squeeze(-1)-h[ids]).square().mean()
            for opt in optimizers:
                opt.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+gl+hl).backward()
            an = torch.nn.utils.clip_grad_norm_(params, cfg['actor_clip'])
            gn = torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), cfg['critic_clip'])
            hn = torch.nn.utils.clip_grad_norm_(policy.auxiliary_critic.parameters(), cfg['critic_clip'])
            for opt in optimizers:
                opt.step()
            stats.append(torch.stack([an, gn, hn, ((ratio-1)-(logp-old[ids])).mean()]))
    delta = base.flatten(params)-before
    return dict(alpha=alpha, auxiliary_lambda=auxiliary_lambda, auxiliary_target_lambda=cfg['auxiliary_target_lambda'],
                scale=float(scale), delta_norm=float(delta.norm()), **dict(zip(
                    ['actor_grad_norm','goal_critic_grad_norm','aux_critic_grad_norm','policy_kl'],
                    torch.stack(stats).mean(0).cpu().tolist()))), delta
