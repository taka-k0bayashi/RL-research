"""Separate Actor GAE lambda from Critic target lambda; common PPO controls."""
import torch
from studies.reward_design.risky_corridor.failure_estimation import learner as base
from studies.reward_design.risky_corridor.signal_ablation import learner as old
from studies.reward_design.risky_corridor.failure_estimation.learner import (
    Policy,actor_parameters,collect,gae,surrogate,flatten,gradient_parts)


def uses_failure_critic(method):return base.uses_failure_critic(method)


def critic_parameters(policy,method):
    return list(policy.combined_critic.parameters()) if method=='PPO' else base.critic_parameters(policy,method)


def signals(data,method,config):
    if method=='PPO':return old.signals(data,'B0',config)
    sig=base.signals(data,'C3' if method=='R0' else method,config)
    if method=='R0':sig['af']=torch.zeros_like(sig['af'])
    if method in ['C0','C1']:
        actor_lambda=config.get('failure_actor_lambda',1. if method=='C1' else .95)
        target_lambda=config.get('failure_target_lambda',1. if method=='C1' else .95)
        sig['af'],_,_=gae(data['reward'][:,:,2],data['vf'],data['active'],actor_lambda)
        _,sig['tf'],_=gae(data['reward'][:,:,2],data['vf'],data['active'],target_lambda)
    sig['ac']=sig['ag']-config['failure_penalty']*sig['af']
    sig['scale']=sig['ac'][data['active']].std().clamp_min(.01)
    return sig


def diagnostics(policy,data,sig,method,penalty):
    if method=='PPO':return old.diagnostics(policy,data,sig,'B0',penalty)
    return base.diagnostics(policy,data,sig,'C3' if method=='R0' else method,penalty)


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
            if method == 'PPO':
                critic_loss = .5*(policy.combined_critic(critic_obs[ids]).squeeze(-1)-targets['tc'][ids]).square().mean()
            else:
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
