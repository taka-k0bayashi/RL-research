"""Delay-only skill gates and inexpensive post-skill cost estimators."""
import torch
from studies.reward_design.risky_corridor.reward_integration import learner as old
from studies.reward_design.risky_corridor.reward_integration.environment import evaluate

Policy=old.Policy
collect=old.collect
signals=old.signals
actor_parameters=old.actor_parameters
flatten=old.flatten
assign=old.assign


def initial_state(method,cfg,seen=0):
    fixed=method in ['J0','J1','J2','J3']
    return dict(remove_step=cfg['auxiliary_removal_step'] if fixed else None,
                ready_step=cfg['constraint_start_step']-1 if fixed else None,
                seen_successes=seen,beta=0.,composite_initialized=False)


def advance(policy,method,completed,state,cfg,seed):
    if method not in ['J4','J5','J6']:return None
    if state['remove_step'] is None and completed>=cfg['auxiliary_removal_step'] and state['seen_successes']>0:
        state['remove_step']=completed
    remove=state['remove_step']
    if method=='J6' or remove is None or state['ready_step'] is not None:return None
    earliest=max(cfg['constraint_start_step']-1,remove+cfg['goal_only_minimum_updates'])
    if completed<earliest or completed%cfg['readiness_interval']:return None
    evaluation_seed=39000000+seed*10000+completed
    value,_=evaluate(policy,cfg['readiness_episodes'],evaluation_seed,cfg,1.)
    ready=value['success']>=cfg['readiness_success']
    if ready:state['ready_step']=completed
    return dict(completed_updates=completed,evaluation_seed=evaluation_seed,ready=ready,**value)


def controls(method,step,state,cfg):
    remove=state['remove_step'];ready=state['ready_step']
    alpha=cfg['auxiliary_weight'] if method=='J7' or remove is None or step<=remove else 0.
    active=ready is not None and step>ready and method not in ['J6','J7']
    mode={'J0':'cpo','J1':'pd','J2':'mc','J3':'standard','J4':'cpo','J5':'pd'}.get(method,'ppo') if active else 'ppo'
    return alpha,mode


def initialize_composite(policy,opts,state,mode):
    if mode=='standard' and not state['composite_initialized']:
        policy.combined_critic.load_state_dict(policy.critic.state_dict())
        opts[3].state.clear()
        state['composite_initialized']=True


def mc_update(policy,opts,data,cfg,alpha,weight):
    sig=signals(data,cfg,alpha);mask=data['active'];obs=data['obs'][mask];latent=data['latent'][mask];logp=data['logp'][mask]
    x=old.ppo.prior.critic_input(obs,data['remaining'][mask],data['position'][mask],False)
    a=(sig['ag']+alpha*sig['ah']-weight*sig['af'])[mask];scale=a.std().clamp_min(.01)
    g=sig['tg'][mask];h=sig['th'][mask];params=actor_parameters(policy);before=flatten(params).clone();kls=[]
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a),device=a.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);new=dist.log_prob(latent[ids]).sum(-1);ratio=(new-logp[ids]).exp()
            objective=old.ppo.base.old.surrogate(ratio,a[ids],cfg['ppo_clip']).mean()/scale
            gl=.5*(policy.critic(x[ids]).squeeze(-1)-g[ids]).square().mean()
            hl=.5*(policy.auxiliary_critic(x[ids]).squeeze(-1)-h[ids]).square().mean()
            for opt in opts:opt.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+gl+hl).backward()
            torch.nn.utils.clip_grad_norm_(params,cfg['actor_clip'])
            for net in [policy.critic,policy.auxiliary_critic]:torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['critic_clip'])
            for opt in opts:opt.step()
            kls.append(((ratio-1)-(new-logp[ids])).mean().detach())
    return dict(scale=float(scale),policy_kl=float(torch.stack(kls).mean())),flatten(params)-before


def update(policy,opts,data,method,step,state,cfg,gradients,seed):
    alpha,mode=controls(method,step,state,cfg)
    weight=state['beta'] if mode=='pd' else cfg['fixed_mc_weight'] if mode=='mc' else cfg['fixed_standard_weight'] if mode=='standard' else 0.
    if mode=='cpo':
        settings=dict(cfg,auxiliary_removal_step=state['remove_step'],constraint_start_step=state['ready_step']+1)
        summary,delta=old.update(policy,opts,data,'I5',step,settings,gradients,seed)
    else:
        if mode in ['pd','mc']:stats,delta=mc_update(policy,opts,data,cfg,alpha,weight)
        elif mode=='standard':stats,delta=old.standard_ppo(policy,opts,data,dict(cfg,failure_penalty=weight),alpha)
        else:stats,delta=old.ppo.update(policy,opts,data,cfg,alpha)
        summary=dict(alpha=alpha,constrained=0,branch=mode,accepted=1,recovery=0,accepted_kl=0.,backtracks=0,
                     candidate_episodes=0,candidate_executed_steps=0,candidate_cost_count=0,candidate_offroad_count=0,candidate_danger_entries=0,
                     predicted_cost=float(data['reward'][:,:,2].sum(0).mean()),candidate_cost_before=0.,candidate_cost_after=0.,policy_kl=stats['policy_kl'],scale=stats['scale'])
    if mode=='pd':
        cost=float(data['reward'][:,:,2].sum(0).mean())
        state['beta']=min(cfg['dual_max'],max(0.,state['beta']+cfg['dual_rate']*(cost-cfg['constraint'])))
    summary.update(mode=mode,beta_used=weight,beta_next=state['beta'])
    return summary,delta
