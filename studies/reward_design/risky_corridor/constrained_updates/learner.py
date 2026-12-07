"""Adaptive weights, empirical CPO and projection of actual Adam candidates."""
import copy
import torch
from torch.distributions.kl import kl_divergence
from studies.reward_design.risky_corridor.e1_baselines import learner as old
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import score_gradients
from studies.reward_design.risky_corridor.constrained_updates.evaluation import evaluate
from studies.reward_design.risky_corridor.constrained_updates.optimization import (
    project_halfspaces, critical_weight, conjugate_gradient, cpo_direction)

Policy=old.Policy
actor_parameters=old.actor_parameters
collect=old.collect
flatten=old.flatten


@torch.no_grad()
def assign(parameters, vector):
    offset=0
    for parameter in parameters:
        parameter.copy_(vector[offset:offset+parameter.numel()].reshape_as(parameter))
        offset+=parameter.numel()
    assert offset==len(vector)


def raw_gradients(policy,data,split=False):
    active=data['active'];total=data['reward'][:,:,[0,2]].sum(0)
    n=active.shape[1]
    def weights(ids):
        selected=total[ids];baseline=(selected.sum(0)-selected)/(len(selected)-1)
        out=torch.zeros((2,*active.shape),device=total.device)
        out[:,:,ids]=(selected-baseline).T[:,None,:]*active[:,ids][None]*n/len(selected)
        return out
    # Same course proportions in the two disjoint subsets (blocks of five).
    ids=torch.arange(n,device=total.device)
    gradients=score_gradients(policy,data,weights(ids))
    halves=[]
    if split:
        for part in [0,1]:
            chosen=ids[(ids//5)%2==part]
            halves.append(score_gradients(policy,data,weights(chosen)))
    return gradients,halves


def trust_candidate(policy,data,start,direction,cfg,cost,limit,recovery):
    """Backtracking on analytic Normal KL and likelihood-ratio surrogates."""
    params=actor_parameters(policy);mask=data['active'];obs=data['obs'][mask]
    with torch.no_grad():
        original=policy.distribution(obs)
        old_mean,old_std=original.mean.clone(),original.stddev.clone()
    signals=old.signals(data,'U',cfg)
    af=signals['af'][mask];ag=signals['ag'][mask]
    n=mask.shape[1]
    for index in range(cfg['line_search_steps']):
        fraction=.5**index;assign(params,start+fraction*direction)
        with torch.no_grad():
            dist=policy.distribution(obs)
            kl=float(kl_divergence(torch.distributions.Normal(old_mean,old_std),dist).sum(-1).mean())
            ratio=(dist.log_prob(data['latent'][mask]).sum(-1)-data['logp'][mask]).exp()
            predicted_cost=cost+float(((ratio-1)*af).sum()/n)
            predicted_goal=float(((ratio-1)*ag).sum()/n)
        feasible=predicted_cost<cost-1e-10 if recovery else predicted_cost<=limit+1e-8
        if kl<=cfg['kl_limit'] and feasible and (recovery or predicted_goal>=0) and torch.isfinite(dist.mean).all():
            return fraction*direction,kl,index+1,predicted_cost
    assign(params,start)
    return torch.zeros_like(direction),0.,cfg['line_search_steps'],cost


def fisher(policy,data,cfg):
    obs=data['obs'][data['active']]
    stride=max(1,len(obs)//cfg['fisher_states']);obs=obs[::stride][:cfg['fisher_states']]
    params=actor_parameters(policy)
    dist=policy.distribution(obs)
    old_dist=torch.distributions.Normal(dist.mean.detach(),dist.stddev.detach())
    kl=kl_divergence(old_dist,dist).sum(-1).mean()
    first=torch.autograd.grad(kl,params,create_graph=True)
    flat=torch.cat([g.flatten() for g in first])
    def multiply(vector):
        values=torch.autograd.grad(flat@vector,params,retain_graph=True)
        return flatten(values)+cfg['fisher_damping']*vector
    return multiply


def update(policy,actor_optimizer,critic_optimizer,data,method,cfg,state,seed):
    gradients,splits=raw_gradients(policy,data,method=='A1')
    gg,gf=gradients;params=actor_parameters(policy);start=flatten(params).clone()
    cost=float(data['reward'][:,:,2].sum(0).mean())
    summary=dict(weight=cfg['failure_penalty'],critical_weight=0.,critical_dot=0.,critical_norm=0.,
        critical_cap=0.,critical_uncertain=0,dual_weight=state.get('dual',0.),
        branch='ppo',candidate_episodes=0,candidate_executed_steps=0,candidate_failures=0,
        accepted=1,recovery=0,linear_feasible=1,backtracks=0,accepted_kl=0.,raw_adam_goal_dot=0.,raw_adam_norm=0.,
        candidate_cost_before=cost,candidate_cost_after=cost,predicted_cost=cost)
    settings=dict(cfg)
    if method=='A1':
        settings['failure_penalty'],info=critical_weight(gg,gf,state.get('weight',0.),cfg,splits)
        state['weight']=settings['failure_penalty'];summary.update(info)
    if method=='A3':
        # Dual value from previous iterations controls this Actor update.
        settings['failure_penalty']=state.get('dual',0.)
    if method!='A4':
        moment_before=copy.deepcopy(actor_optimizer.state_dict())
        ppo_stats,_=old.update(policy,actor_optimizer,critic_optimizer,data,'P' if method=='A2' else 'U',settings)
        summary.update({k:ppo_stats[k] for k in ['actor_grad_norm','critic_grad_norm','policy_kl','update_clip_fraction']})
        candidate=flatten(params)-start
        raw_candidate=candidate.clone()
        summary.update(raw_adam_goal_dot=float(gg@candidate),raw_adam_norm=float(candidate.norm()))
        if method=='A5':assign(params,start)
    else:
        # Time-aware objective critic remains trained; no cost critic/entropy/PPO
        # clipping is used by the CPO-style Actor.
        sig=old.signals(data,'U',cfg)
        ag=score_gradients(policy,data,(sig['ag']*data['active'])[None])[0]
        multiply=fisher(policy,data,cfg)
        ng=conjugate_gradient(multiply,ag,cfg['cg_steps'])
        nf=conjugate_gradient(multiply,gf,cfg['cg_steps'])
        candidate,branch=cpo_direction(ag,gf,ng,nf,cost-cfg['constraint'],cfg['kl_limit'])
        summary['branch']=branch;summary['recovery']=int(branch.startswith('recovery'))
        raw_candidate=candidate.clone()
        obs=data['obs'][data['active']]
        remaining=data['remaining'][data['active']]
        target=sig['tg'][data['active']]
        critic_optimizer.zero_grad()
        prediction=policy.critic(torch.cat([obs,remaining[:,None]],-1)).squeeze(-1)
        (.5*(prediction-target).square().mean()).backward()
        norm=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip'])
        critic_optimizer.step()
        summary.update(actor_grad_norm=float(ag.norm()),critic_grad_norm=float(norm),policy_kl=0.,update_clip_fraction=0.)
    if method in ['A4','A5']:
        if method=='A5':
            projected=project_halfspaces(candidate,torch.stack([-gg,gf]),
                torch.tensor([0.,cfg['constraint']-cost],device=gg.device))
            summary['linear_feasible']=int(projected is not None)
            if projected is None:
                projected=-gf*(max(cost-cfg['constraint'],0.)+1e-4)/(gf@gf).clamp_min(1e-16)
                summary['recovery']=1
            candidate=projected;summary['branch']='adam_projection' if summary['linear_feasible'] else 'recovery_infeasible'
        # Fresh, common-random-number simulations. These are extra experience,
        # independent of training, never a certificate of the true cost.
        def assess():
            with torch.random.fork_rng(devices=[0]):
                value,_=evaluate(policy,cfg['candidate_episodes'],seed,cfg['disturbance_sigma'],1.)
            summary['candidate_episodes']+=value['episodes']
            summary['candidate_failures']+=value['failure_count']
            summary['candidate_executed_steps']+=value['executed_steps']
            return value['failure']
        assign(params,start);before_cost=assess();summary['candidate_cost_before']=before_cost
        projected_candidate=candidate.clone();accepted=False
        for attempt in range(cfg['candidate_attempts']):
            recovery=bool(summary['recovery']) or attempt>0
            if attempt>0:
                # A trust-region cost-descent fallback when local protection
                # or independent candidate acceptance fails.
                candidate=-gf*(.01/max(float(gf.norm()),1e-12))
                summary['branch']='recovery_candidate';summary['recovery']=1
            assign(params,start)
            delta,kl,trials,predicted=trust_candidate(policy,data,start,candidate,cfg,cost,cfg['constraint'],recovery)
            summary['backtracks']+=trials
            if float(delta.norm())<=1e-16:continue
            after_cost=assess()
            allowed=(after_cost<=cfg['constraint']+1e-8 if before_cost<=cfg['constraint'] else after_cost<before_cost-1e-8)
            if allowed:
                accepted=True;summary.update(candidate_cost_after=after_cost,accepted_kl=kl,predicted_cost=predicted)
                break
        if not accepted:
            assign(params,start)
            if method=='A5':actor_optimizer.load_state_dict(moment_before)
        summary['accepted']=int(accepted)
    if method=='A3':state['dual']=min(cfg['dual_max'],max(0.,state.get('dual',0.)+cfg['dual_rate']*(cost-cfg['constraint'])))
    delta=flatten(params)-start
    if method not in ['A4','A5']:projected_candidate=raw_candidate
    summary.update(weight=settings['failure_penalty'],dual_weight=state.get('dual',0.),
        raw_goal_norm=float(gg.norm()),raw_cost_norm=float(gf.norm()),
        goal_dot_delta=float(gg@delta),cost_dot_delta=float(gf@delta),
        actor_delta_norm=float(delta.norm()),cost=cost,linear_goal_change=float(gg@delta),
        linear_cost=cost+float(gf@delta))
    return summary,delta,gradients,torch.stack([raw_candidate,projected_candidate])
