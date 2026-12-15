"""Skill gates held fixed; vary only late cost treatment and dual target."""
from studies.reward_design.risky_corridor.skill_gated_updates import learner as prior

Policy=prior.Policy
collect=prior.collect
signals=prior.signals
actor_parameters=prior.actor_parameters
flatten=prior.flatten
assign=prior.assign
initialize_composite=prior.initialize_composite


def initial_state(method,cfg,seen=0):
    return prior.initial_state('J6' if method=='T5' else 'J5',cfg,seen)


def advance(policy,method,completed,state,cfg,seed):
    return prior.advance(policy,'J6' if method=='T5' else 'J5',completed,state,cfg,seed)


def controls(method,step,state,cfg):
    alpha,mode=prior.controls('J6' if method=='T5' else 'J5',step,state,cfg)
    if mode=='pd':mode={'T3':'mc','T4':'standard'}.get(method,mode)
    return alpha,mode


def update(policy,opts,data,method,step,state,cfg,gradients,seed):
    alpha,mode=controls(method,step,state,cfg)
    # Keep readiness/environment/evaluation at final constraint .15. Only the
    # late dual recurrence uses the stricter target, with beta initially zero.
    settings=dict(cfg,constraint=cfg['dual_target'] if mode=='pd' else cfg['constraint'])
    mapped={'pd':'J5','mc':'J2','standard':'J3','ppo':'J6'}[mode]
    return prior.update(policy,opts,data,mapped,step,state,settings,gradients,seed)
