"""Failure critic, temporal credit and LOO ablation; ascent gradient convention."""
import torch
from rl_lab.algorithms.risky_corridor_ppo import loo
from studies.reward_design.risky_corridor.signal_ablation.learner import (
    Policy, actor_parameters, collect, gae, surrogate, flatten, gradient_parts,
    diagnostics as base_diagnostics)


def uses_failure_critic(method):
    return method in ['C0', 'C1', 'C5']


def critic_parameters(policy, method):
    nets = [policy.critic]
    if uses_failure_critic(method):
        nets.append(policy.failure_critic)
    return [p for net in nets for p in net.parameters()]


def signals(data, method, config):
    if method not in ['C0','C1','C2','C3','C4','C5']:
        raise ValueError(method)
    mask = data['active']
    g, f = data['reward'][:,:,0], data['reward'][:,:,2]
    ag, tg, rg = gae(g, data['vg'], mask, config['gae_lambda'])
    value = data['vf'] if uses_failure_critic(method) else torch.zeros_like(data['vf'])
    lam = 1. if method in ['C1','C3','C4'] else .95
    af, tf, rf = gae(f, value, mask, lam)
    if method == 'C4':
        failure = f.sum(0)
        baseline, _ = loo(failure)
        af = (failure-baseline).expand_as(ag)*mask
    if method == 'C5' and f.sum() == 0:
        # Only Actor failure advantage changes. Critic target remains its GAE target.
        af = torch.zeros_like(af)
    ac = ag-config['failure_penalty']*af
    _, tc, rc = gae(g-config['failure_penalty']*f, data['vc'], mask, config['gae_lambda'])
    scale_mode = config['scale_mode']
    if scale_mode == 'dynamic':
        scale = ac[mask].std().clamp_min(.01)
    elif scale_mode == 'fixed':
        scale = torch.as_tensor(config['fixed_scale'],device=ac.device,dtype=ac.dtype)
        if scale <= 0:
            raise ValueError('fixed_scale must be positive')
    else:
        raise ValueError(scale_mode)
    return dict(ag=ag,af=af,ac=ac,tg=tg,tf=tf,tc=tc,rg=rg,rf=rf,rc=rc,scale=scale)


def diagnostics(policy, data, sig, method, penalty):
    values = base_diagnostics(policy,data,sig,'B1' if uses_failure_critic(method) else 'B3',penalty)
    values.update(failure_gae_lambda=1. if method in ['C1','C3','C4'] else .95,
                  failure_loo=int(method=='C4'),zero_failure_gate=int(method=='C5'))
    return values


def update(policy, actor_optimizer, critic_optimizer, data, method, config, measure_after=False, capture=False):
    sig = signals(data, method, config)
    grads, summary = gradient_parts(policy, data, sig, method, config)
    summary.update(diagnostics(policy, data, sig, method, config['failure_penalty']))
    actor = actor_parameters(policy)
    before = flatten(actor).clone()
    mask = data['active']
    obs, latent, old = data['obs'][mask], data['latent'][mask], data['logp'][mask]
    critic_obs = torch.cat([obs, data['remaining'][mask][:, None]], -1)
    ag, af, ac = sig['ag'][mask], sig['af'][mask], sig['ac'][mask]
    targets = {k: sig[k][mask] for k in ['tg','tf','tc']}
    critic_params = critic_parameters(policy, method)
    stats = []
    for _ in range(config['epochs']):
        for ids in torch.randperm(len(ac), device=obs.device).split(config['minibatch_size']):
            dist = policy.distribution(obs[ids])
            logp = dist.log_prob(latent[ids]).sum(-1)
            ratio = (logp-old[ids]).exp()
            objective = surrogate(ratio, ac[ids], config['ppo_clip']).mean()/sig['scale']
            critic_loss = .5*(policy.critic(critic_obs[ids]).squeeze(-1)-targets['tg'][ids]).square().mean()
            if uses_failure_critic(method):
                critic_loss += .5*(policy.failure_critic(critic_obs[ids]).squeeze(-1)-targets['tf'][ids]).square().mean()
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            (-objective-config['entropy']*dist.entropy().sum(-1).mean()+critic_loss).backward()
            actor_norm = torch.nn.utils.clip_grad_norm_(actor, config['actor_clip'])
            critic_norm = torch.nn.utils.clip_grad_norm_(critic_params, config['critic_clip'])
            actor_optimizer.step()
            critic_optimizer.step()
            with torch.no_grad():
                stats.append(torch.stack([actor_norm,critic_norm,((ratio-1)-(logp-old[ids])).mean(),
                                          ((ratio-1).abs()>config['ppo_clip']).float().mean()]))
    delta = flatten(actor)-before
    gg, ge, residual, mc = grads
    summary.update(actor_delta_norm=float(delta.norm()), goal_dot_delta=float(torch.dot(gg,delta)),
        weighted_failure_dot_delta=float(config['failure_penalty']*torch.dot(ge,delta)),
        value_residual_dot_delta=float(torch.dot(residual,delta)), mc_goal_dot_delta=float(torch.dot(mc,delta)),
        total_surrogate_dot_delta=float(torch.dot(gg+config['failure_penalty']*ge+residual,delta)))
    summary.update(zip(['actor_grad_norm','critic_grad_norm','policy_kl','update_clip_fraction'],
                       torch.stack(stats).mean(0).cpu().tolist()))
    if measure_after:
        _, after = gradient_parts(policy, data, sig, method, config)
        summary.update({'after_'+k:v for k,v in after.items()})
    return (summary, delta, grads) if capture else (summary, delta)
