"""Reuse published update rules; add only a goal-only trust-region control."""
import torch
from torch.distributions.kl import kl_divergence
from studies.reward_design.risky_corridor.constrained_updates import learner as prior
from studies.reward_design.risky_corridor.constrained_updates.optimization import conjugate_gradient
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients

Policy=prior.Policy
actor_parameters=prior.actor_parameters
flatten=prior.flatten
collect=prior.collect
assign=prior.assign

MAP={'T0':'A0','T1':'A3','T2':'A4','T3':'A5','T4':'A2','T5':'A3','T6':'A4','T7':'A5'}


def update(policy,actor_optimizer,critic_optimizer,data,method,cfg,state,seed):
    settings=dict(cfg)
    if method=='T0':settings['failure_penalty']=0.
    if method=='T4':settings['failure_penalty']=10.
    if method not in ['GR','GP']:
        return prior.update(policy,actor_optimizer,critic_optimizer,data,MAP[method],settings,state,seed)
    # The same goal-GAE/Fisher/CG and Critic treatment as A4, without any cost
    # constraint, recovery or independent candidate simulation.
    gradients,_=prior.raw_gradients(policy,data)
    params=actor_parameters(policy);start=flatten(params).clone()
    sig=prior.old.signals(data,'U',cfg);mask=data['active'];n=mask.shape[1]
    goal=score_gradients(policy,data,(sig['ag']*mask)[None])[0]
    multiply=prior.fisher(policy,data,cfg)
    natural=conjugate_gradient(multiply,goal,cfg['cg_steps'])
    quadratic=float(goal@natural)
    candidate=natural*(2*cfg['kl_limit']/max(quadratic,1e-16))**.5
    obs=data['obs'][mask];latent=data['latent'][mask];logp=data['logp'][mask]
    with torch.no_grad():
        old=policy.distribution(obs)
        old=torch.distributions.Normal(old.mean.clone(),old.stddev.clone())
    accepted=False;kl=0.;trials=0
    for i in range(cfg['line_search_steps']):
        trials=i+1;assign(params,start+.5**i*candidate)
        with torch.no_grad():
            dist=policy.distribution(obs)
            measured=float(kl_divergence(old,dist).sum(-1).mean())
            gain=float((((dist.log_prob(latent).sum(-1)-logp).exp()-1)*sig['ag'][mask]).sum()/n)
        if measured<=cfg['kl_limit'] and gain>=0:
            accepted=True;kl=measured;break
    if not accepted:assign(params,start)
    critic_optimizer.zero_grad()
    x=torch.cat([obs,data['remaining'][mask][:,None]],-1)
    (.5*(policy.critic(x).squeeze(-1)-sig['tg'][mask]).square().mean()).backward()
    norm=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip']);critic_optimizer.step()
    delta=flatten(params)-start;gg,gf=gradients
    cost=float(data['reward'][:,:,2].sum(0).mean())
    summary=dict(weight=0.,critical_weight=0.,critical_dot=0.,critical_norm=0.,critical_cap=0.,critical_uncertain=0,
        dual_weight=0.,branch='goal_only_tr',candidate_episodes=0,candidate_executed_steps=0,candidate_failures=0,
        accepted=int(accepted),recovery=0,linear_feasible=1,backtracks=trials,accepted_kl=kl,
        raw_adam_goal_dot=0.,raw_adam_norm=0.,candidate_cost_before=cost,candidate_cost_after=cost,
        predicted_cost=cost,actor_grad_norm=float(goal.norm()),critic_grad_norm=float(norm),policy_kl=kl,
        update_clip_fraction=0.,raw_goal_norm=float(gg.norm()),raw_cost_norm=float(gf.norm()),
        goal_dot_delta=float(gg@delta),cost_dot_delta=float(gf@delta),actor_delta_norm=float(delta.norm()),
        cost=cost,linear_goal_change=float(gg@delta),linear_cost=cost+float(gf@delta))
    return summary,delta,gradients,torch.stack([candidate,candidate])
