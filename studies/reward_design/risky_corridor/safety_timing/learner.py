"""Published CPO-style rule with explicit candidate-evaluation budget handling."""
import torch
from studies.reward_design.risky_corridor.constrained_updates import learner as prior
from studies.reward_design.risky_corridor.constrained_updates.optimization import conjugate_gradient,cpo_direction
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.safety_timing.environment import evaluate

Policy=prior.Policy
actor_parameters=prior.actor_parameters
flatten=prior.flatten
assign=prior.assign
collect=prior.collect


def update(policy,actor_optimizer,critic_optimizer,data,method,cfg,state,seed):
    if method in ['R0','P10']:
        settings=dict(cfg,failure_penalty=0. if method=='R0' else 10.)
        return prior.update(policy,actor_optimizer,critic_optimizer,data,'A0' if method=='R0' else 'A2',settings,state,seed)
    gradients,_=prior.raw_gradients(policy,data);gg,gf=gradients
    params=actor_parameters(policy);start=flatten(params).clone()
    cost=float(data['reward'][:,:,2].sum(0).mean())
    sig=prior.old.signals(data,'U',cfg)
    goal=score_gradients(policy,data,(sig['ag']*data['active'])[None])[0]
    multiply=prior.fisher(policy,data,cfg)
    ng=conjugate_gradient(multiply,goal,cfg['cg_steps']);nf=conjugate_gradient(multiply,gf,cfg['cg_steps'])
    candidate,branch=cpo_direction(goal,gf,ng,nf,cost-cfg['constraint'],cfg['kl_limit'])
    original=candidate.clone()
    summary=dict(branch=branch,recovery=int(branch.startswith('recovery')),accepted=0,accepted_kl=0.,backtracks=0,
        candidate_episodes=0,candidate_executed_steps=0,candidate_failures=0,candidate_cost_before=cost,candidate_cost_after=cost,
        predicted_cost=cost,actor_grad_norm=float(goal.norm()),critic_grad_norm=0.,cost=cost)
    obs=data['obs'][data['active']];remaining=data['remaining'][data['active']]
    critic_optimizer.zero_grad()
    prediction=policy.critic(torch.cat([obs,remaining[:,None]],-1)).squeeze(-1)
    (.5*(prediction-sig['tg'][data['active']]).square().mean()).backward()
    summary['critic_grad_norm']=float(torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip']))
    critic_optimizer.step()
    def assess():
        with torch.random.fork_rng(devices=[0]):
            value=evaluate(policy,cfg['candidate_episodes'],seed,cfg)
        summary['candidate_episodes']+=value['episodes'];summary['candidate_failures']+=value['failure_count']
        summary['candidate_executed_steps']+=value['executed_steps']
        return value['failure']
    before=assess() if cfg['candidate_episodes'] else cost
    summary['candidate_cost_before']=before
    for attempt in range(cfg['candidate_attempts']):
        recovery=bool(summary['recovery']) or attempt>0
        if attempt>0:
            candidate=-gf*(.01/max(float(gf.norm()),1e-12));summary.update(branch='recovery_candidate',recovery=1)
        assign(params,start)
        delta,kl,trials,predicted=prior.trust_candidate(policy,data,start,candidate,cfg,cost,cfg['constraint'],recovery)
        summary['backtracks']+=trials
        if float(delta.norm())<=1e-16:continue
        after=assess() if cfg['candidate_episodes'] else predicted
        allowed=(after<=cfg['constraint']+1e-8 if before<=cfg['constraint'] else after<before-1e-8)
        if allowed:
            summary.update(accepted=1,accepted_kl=kl,predicted_cost=predicted,candidate_cost_after=after);break
    if not summary['accepted']:assign(params,start)
    delta=flatten(params)-start
    summary.update(goal_dot_delta=float(gg@delta),cost_dot_delta=float(gf@delta),actor_delta_norm=float(delta.norm()),
        raw_goal_norm=float(gg.norm()),raw_cost_norm=float(gf.norm()),linear_cost=cost+float(gf@delta))
    return summary,delta,gradients,torch.stack([original,original])
