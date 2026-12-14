"""Role-separated PPO/PBRS/episodic cost and one common CPO-style update."""
import torch
from torch.distributions.kl import kl_divergence
from studies.reward_design.risky_corridor.pbrs_horizon import learner as ppo
from studies.reward_design.risky_corridor.constrained_updates import learner as trust
from studies.reward_design.risky_corridor.constrained_updates.optimization import conjugate_gradient,cpo_direction
from studies.reward_design.risky_corridor.reward_integration.environment import evaluate

Policy=ppo.Policy
actor_parameters=ppo.base.actor_parameters
flatten=ppo.base.flatten
assign=trust.assign


def schedule(method,step,cfg):
    alpha=cfg['auxiliary_weight'] if method in ['I1','I2','I4','I5'] and step<=cfg['auxiliary_removal_step'] else 0.
    constrained=method in ['I3','I4'] or method=='I5' and step>=cfg['constraint_start_step']
    return alpha,constrained


@torch.no_grad()
def collect(policy,env):
    data=ppo.collect(policy,env)
    x=ppo.prior.critic_input(data['obs'],data['remaining'],data['position'],False)
    data['vc']=policy.combined_critic(x).squeeze(-1)
    data['events']=torch.stack(env.extra)
    return data


def signals(data,cfg,alpha):
    sig=ppo.signals(data,cfg,.95)
    cost=data['reward'][:,:,2].sum(0)
    loo=(cost.sum()-cost)/(len(cost)-1)
    sig['af']=(cost-loo)[None,:].expand_as(data['active'])*data['active']
    combined=data['reward'][:,:,0]+alpha*data['reward'][:,:,1]-cfg['failure_penalty']*data['reward'][:,:,2]
    sig['combined'],sig['tc'],_=ppo.base.gae(combined,data['vc'],data['active'],cfg['gae_lambda'])
    return sig


def train_critics(policy,opts,data,sig,cfg):
    mask=data['active']; x=ppo.prior.critic_input(data['obs'][mask],data['remaining'][mask],data['position'][mask],False)
    for opt in opts:opt.zero_grad()
    gl=.5*(policy.critic(x).squeeze(-1)-sig['tg'][mask]).square().mean()
    hl=.5*(policy.auxiliary_critic(x).squeeze(-1)-sig['th'][mask]).square().mean()
    (gl+hl).backward()
    gn=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip'])
    hn=torch.nn.utils.clip_grad_norm_(policy.auxiliary_critic.parameters(),cfg['critic_clip'])
    opts[1].step();opts[2].step()
    return float(gn),float(hn)


def standard_ppo(policy,opts,data,cfg,alpha):
    # Component critics are diagnostic only here. Actor uses one composite GAE.
    sig=signals(data,cfg,alpha); mask=data['active']; obs=data['obs'][mask]; latent=data['latent'][mask]; old=data['logp'][mask]
    x=ppo.prior.critic_input(obs,data['remaining'][mask],data['position'][mask],False)
    a=sig['combined'][mask];scale=a.std().clamp_min(.01); params=actor_parameters(policy);before=flatten(params).clone();kl=[]
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a),device=a.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]); logp=dist.log_prob(latent[ids]).sum(-1); ratio=(logp-old[ids]).exp()
            objective=ppo.base.old.surrogate(ratio,a[ids],cfg['ppo_clip']).mean()/scale
            losses=[.5*(net(x[ids]).squeeze(-1)-target[mask][ids]).square().mean() for net,target in [(policy.critic,sig['tg']),(policy.auxiliary_critic,sig['th']),(policy.combined_critic,sig['tc'])]]
            for opt in opts:opt.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+sum(losses)).backward()
            torch.nn.utils.clip_grad_norm_(params,cfg['actor_clip'])
            for net in [policy.critic,policy.auxiliary_critic,policy.combined_critic]:torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['critic_clip'])
            for opt in opts:opt.step()
            kl.append(((ratio-1)-(logp-old[ids])).mean().detach())
    return dict(policy_kl=float(torch.stack(kl).mean()),scale=float(scale)),flatten(params)-before


def line_search(policy,data,start,direction,sig,cfg,cost,recovery):
    mask=data['active']; obs=data['obs'][mask]; latent=data['latent'][mask]; logp=data['logp'][mask]; n=mask.shape[1]
    assign(actor_parameters(policy),start)
    with torch.no_grad():
        old=policy.distribution(obs); old=torch.distributions.Normal(old.mean.clone(),old.stddev.clone())
    for i in range(cfg['line_search_steps']):
        d=(.5**i)*direction;assign(actor_parameters(policy),start+d)
        with torch.no_grad():
            dist=policy.distribution(obs);kl=float(kl_divergence(old,dist).sum(-1).mean())
            ratio=(dist.log_prob(latent).sum(-1)-logp).exp()
            predicted_cost=cost+float(((ratio-1)*sig['af'][mask]).sum()/n)
            predicted_objective=float(((ratio-1)*sig['objective'][mask]).sum()/n)
        feasible=predicted_cost<cost-1e-10 if recovery else predicted_cost<=cfg['constraint']+1e-8
        if kl<=cfg['kl_limit'] and feasible and (recovery or predicted_objective>=0) and torch.isfinite(dist.mean).all():
            return d,kl,i+1,predicted_cost
    assign(actor_parameters(policy),start)
    return torch.zeros_like(direction),0.,cfg['line_search_steps'],cost


def update(policy,opts,data,method,step,cfg,gradients,seed):
    alpha,constrained=schedule(method,step,cfg)
    summary=dict(alpha=alpha,constrained=int(constrained),branch='ppo',accepted=1,recovery=0,accepted_kl=0.,backtracks=0,
                 candidate_episodes=0,candidate_executed_steps=0,candidate_cost_count=0,candidate_offroad_count=0,candidate_danger_entries=0,
                 predicted_cost=float(data['reward'][:,:,2].sum(0).mean()),candidate_cost_before=0.,candidate_cost_after=0.)
    if not constrained:
        if method=='I2':stats,delta=standard_ppo(policy,opts,data,cfg,alpha)
        else:stats,delta=ppo.update(policy,opts,data,cfg,alpha)
        summary.update(policy_kl=stats['policy_kl'],scale=stats['scale'])
        return summary,delta
    sig=signals(data,cfg,alpha); sig['objective']=sig['ag']+alpha*sig['ah']
    goal=gradients[0]+alpha*gradients[1]; cost_gradient=gradients[2]
    params=actor_parameters(policy);start=flatten(params).clone();cost=float(data['reward'][:,:,2].sum(0).mean())
    multiply=trust.fisher(policy,data,cfg)
    ng=conjugate_gradient(multiply,goal,cfg['cg_steps']);nf=conjugate_gradient(multiply,cost_gradient,cfg['cg_steps'])
    candidate,branch=cpo_direction(goal,cost_gradient,ng,nf,cost-cfg['constraint'],cfg['kl_limit'])
    summary.update(branch=branch,recovery=int(branch.startswith('recovery')))
    train_critics(policy,opts,data,sig,cfg)

    def assess():
        # evaluate() owns simulator/action RNGs and leaves training RNG unchanged.
        value,_=evaluate(policy,cfg['candidate_episodes'],seed,cfg,1.)
        for field,source in [('candidate_episodes','episodes'),('candidate_executed_steps','executed_steps'),('candidate_cost_count','cost_count'),('candidate_offroad_count','offroad_count'),('candidate_danger_entries','danger_entries')]:
            summary[field]+=value[source]
        return value['cost']

    assign(params,start);before=assess();summary['candidate_cost_before']=before;summary['accepted']=0
    for attempt in range(cfg['candidate_attempts']):
        recovery=bool(summary['recovery']) or attempt>0
        if attempt>0:
            candidate=-cost_gradient*(.01/max(float(cost_gradient.norm()),1e-12));summary.update(branch='recovery_candidate',recovery=1)
        d,kl,trials,predicted=line_search(policy,data,start,candidate,sig,cfg,cost,recovery)
        summary['backtracks']+=trials
        if float(d.norm())<=1e-16:continue
        after=assess()
        allowed=after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before-1e-8
        if allowed:
            summary.update(accepted=1,accepted_kl=kl,predicted_cost=predicted,candidate_cost_after=after);break
    if not summary['accepted']:assign(params,start)
    delta=flatten(params)-start
    summary.update(policy_kl=summary['accepted_kl'],scale=1.)
    return summary,delta
