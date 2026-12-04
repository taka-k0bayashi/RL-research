"""Factorial separation of behavior distribution and skill objective.

All M methods use one joint constrained update, the same reference-control
metric, the same batch sizes and the same acceptance rule. No model risk is
available to learning; FAILURE appears only in simulator draw().
"""
from functools import lru_cache
from math import comb, fsum

import numpy as np

from rl_lab.algorithms.risky_progress_learning import V
from rl_lab.algorithms.risky_progress_skill import MU, gauge, metric, exact_kl
from rl_lab.algorithms.risky_progress_skill_sampled import policy


def binomial_upper(k, n, alpha=.05):
    """One-sided Clopper-Pearson upper bound by binomial-tail inversion."""
    if n < 1 or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError('Require 0<=k<=n, n>0, 0<alpha<1')
    if k == n:
        return 1.
    if k == 0:
        return float(-np.expm1(np.log(alpha)/n))
    low, high = 0., 1.
    for _ in range(60):
        p = (low+high)/2
        tail = fsum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if tail > alpha:
            low = p
        else:
            high = p
    return (low+high)/2


@lru_cache(maxsize=8)
def upper_table(n, alpha=.05):
    return np.array([binomial_upper(k,n,alpha) for k in range(n+1)])


def draw(theta, rng, n, rho=0.):
    from rl_lab.algorithms.risky_progress_skill import FAILURE
    state = policy(theta)
    # Retain the latent source as well as the marginal b_rho. Training
    # failures from reference generation must not disappear into actual risk.
    weights=np.stack(((1-rho)*state['pv'],rho*MU))
    counts = rng.multinomial(n,(weights[:,:,None]*state['pu'][None]).ravel()).reshape(2,5,5)
    return counts, rng.binomial(counts,FAILURE)


def weighted_estimates(state, counts, failures, rho):
    counts=np.asarray(counts,dtype=np.int64);failures=np.asarray(failures,dtype=np.int64)
    size=counts.sum();pv,pu=state['pv'],state['pu'];b=(1-rho)*pv+rho*MU
    actual_ratio=np.divide(pv,b,out=np.zeros(5),where=b>0)
    skill_ratio=np.divide(MU,b,out=np.zeros(5),where=(b>0)&(counts.sum(-1)>0))
    velocity_mass=failures.sum(-1)/size
    raw=np.zeros((6,5));skill=np.zeros_like(raw)
    raw[0]=np.divide(-velocity_mass,b,out=np.zeros(5),where=b>0)
    common=np.divide(-failures/size,b[:,None]*pu,out=np.zeros((5,5)),where=(b[:,None]*pu)>0)
    factor=np.divide(pv,MU,out=np.zeros(5),where=MU>0)
    raw[1:]=factor[:,None]*common
    skill[1:]=common;skill[1:][MU==0]=0.
    seen=counts.sum(-1)
    def ess(weights):
        den=float(seen@(weights*weights));num=float(seen@weights)
        return num*num/den if den>0 else 0.
    diagnostics=dict(estimated_actual_cost=float(actual_ratio@velocity_mass),
        estimated_skill_cost=float(skill_ratio@velocity_mass),actual_ess=ess(actual_ratio),skill_ess=ess(skill_ratio),
        maximum_observed_skill_weight=float(skill_ratio.max()),
        unobserved_reference_mass=float(MU[seen==0].sum()),unsupported_reference_mass=float(MU[b==0].sum()))
    return gauge(raw),gauge(skill),diagnostics


def reference_metric(state,left,right):
    return metric(state,left,right,weights=MU)


def constrained_direction(state, goal, cost, violation, ceiling):
    a=reference_metric(state,goal,goal);b=reference_metric(state,cost,cost)
    cross=reference_metric(state,goal,cost);radius=np.sqrt(2*ceiling)
    if b==0:
        return (radius/np.sqrt(a)*goal if a>0 else np.zeros_like(goal)),violation>0
    if -violation < -radius*np.sqrt(b):
        return -radius/np.sqrt(b)*cost,True
    free=radius/np.sqrt(a)*goal if a>0 else np.zeros_like(goal)
    if reference_metric(state,cost,free)<=-violation:
        return free,False
    base=-violation/b*cost;parallel=goal-cross/b*cost
    available=max(0.,radius**2-violation**2/b);norm=reference_metric(state,parallel,parallel)
    return gauge(base+(np.sqrt(available/norm)*parallel if norm>0 else 0.)),False


def update(theta,rng,config,rho,skill_weight,reward=V,frozen=False,supplied=None):
    all_counts=[];all_failures=[]
    def sample(point,behavior_rho):
        slot=len(all_counts)
        c,f=draw(point,rng,config['slot_size'],behavior_rho) if supplied is None else supplied[slot]
        c,f=np.asarray(c,dtype=np.int64),np.asarray(f,dtype=np.int64)
        assert c.shape==(2,5,5) and f.shape==(2,5,5) and c.sum()==config['slot_size']
        assert (f>=0).all() and (f<=c).all()
        all_counts.append(c);all_failures.append(f)
        return c.sum(0),f.sum(0)
    state=policy(theta);c0,f0=sample(theta,rho);c1,f1=sample(theta,rho)
    raw,skill,diag=weighted_estimates(state,c0+c1,f0+f1,rho)
    goal=np.zeros((6,5));goal[0]=reward;goal=gauge(goal+skill_weight*skill)
    if frozen:
        goal[1:]=0.;raw[1:]=0.
    direction,recovery=constrained_direction(state,goal,-raw,diag['estimated_actual_cost']-config['delta'],config['kl_ceiling'])
    maximum=np.max(abs(direction));scale=min(1.,config['logit_increment_cap']/maximum) if maximum>0 else 1.
    for _ in range(45):
        proposal=theta+scale*direction
        if (exact_kl(state,proposal-theta)<=config['kl_ceiling']*(1+1e-10)
                and exact_kl(state,proposal-theta,weights=MU)<=config['kl_ceiling']*(1+1e-10)):
            break
        scale*=.5
    else:
        proposal=theta.copy();scale=0.
    _,f2=sample(proposal,0.);_,f3=sample(proposal,0.)
    n=2*config['slot_size'];k=int(f2.sum()+f3.sum())
    point=k/n;upper=upper_table(n,config['assessment_alpha'])[k]
    accepted=point<=config['delta']
    final=proposal if accepted else theta.copy()
    info=dict(proposal=proposal,counts=np.stack(all_counts),failures=np.stack(all_failures),
        actual_kl=exact_kl(state,final-theta),reference_kl=exact_kl(state,final-theta,weights=MU),
        accepted=bool(accepted),ucb_would_accept=bool(upper<=config['delta']),assessment_failures=k,
        assessment_upper=float(upper),recovery=bool(recovery),scale=float(scale),**diag)
    return final,info


def frozen_optimum(conditional,reward,delta=.05):
    """Exact categorical constrained optimum: a feasible vertex has <=2 speeds."""
    best=-np.inf;distribution=np.zeros(5)
    for i in range(5):
        if conditional[i]<=delta and reward[i]>best:
            best=float(reward[i]);distribution=np.eye(5)[i]
        for j in range(i):
            if (conditional[i]-delta)*(conditional[j]-delta)<0:
                weight=(delta-conditional[j])/(conditional[i]-conditional[j])
                value=weight*reward[i]+(1-weight)*reward[j]
                if value>best:
                    best=float(value);distribution=np.zeros(5);distribution[i]=weight;distribution[j]=1-weight
    if not np.isfinite(best):
        raise ValueError('No feasible categorical distribution')
    return best,distribution
