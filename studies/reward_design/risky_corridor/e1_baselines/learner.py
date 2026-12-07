"""State/trajectory baselines and a separately gated conditional/projection comparison."""
import torch
from studies.reward_design.risky_corridor.failure_estimation import learner as base
from studies.reward_design.risky_corridor.signal_ablation.learner import loss_parts
from studies.reward_design.risky_corridor.failure_estimation.learner import (
    Policy,actor_parameters,collect,gae,surrogate,flatten,gradient_parts)

MAP={'M0':'C1','M1':'C3','M2':'C4','M3':'C1','M4':'C1','M5':'C5','U':'C4','Q':'C4','P':'C4'}


def uses_failure_critic(method):return method in ['M0','M3','M4','M5']


def critic_parameters(policy,method):
    nets=[policy.critic]+([policy.failure_critic] if uses_failure_critic(method) else [])
    return [p for net in nets for p in net.parameters()]


def optimal_beta(y0,y1):
    # Each row is an independently collected batch gradient, not a time step.
    x=y0.double()-y0.double().mean(0)
    d=(y1-y0).double();d=d-d.mean(0)
    denom=d.square().sum()
    if denom<=1e-16:return 0.,float(denom)
    return float((-((x*d).sum())/denom).clamp(0,1)),float(denom)


def conditional_cost(data,k):
    failure=data['reward'][:,:,2].sum(0)
    length=data['active'].sum(0).clamp_min(1)
    speed=data['reward'][:,:,0].sum(0)*500/length
    course=torch.arange(len(failure),device=failure.device)%5
    signal=torch.zeros_like(failure);distances=[];counts=[]
    for i in range(len(failure)):
        ids=torch.where((course==course[i]) & (torch.arange(len(failure),device=failure.device)!=i))[0]
        if len(ids)==0:continue
        neighbors=ids[torch.argsort((speed[ids]-speed[i]).abs(),stable=True)[:k]]
        signal[i]=failure[i]-failure[neighbors].mean()
        distances.append((speed[neighbors]-speed[i]).abs().mean());counts.append(len(neighbors))
    return signal,dict(neighbor_distance_mean=float(torch.stack(distances).mean()) if distances else 0.,
        neighbor_count_mean=sum(counts)/len(counts) if counts else 0.,singletons=len(failure)-len(counts))


def project(goal,exclusion):
    dot=goal@exclusion;norm=goal@goal
    if norm<=1e-20:return exclusion,False,True
    return exclusion-dot.clamp_max(0)/norm*goal,bool(dot<0),False


def signals(data,method,config):
    sig=base.signals(data,MAP[method],config)
    if method in ['M3','M4']:
        beta=.5 if method=='M3' else config['beta']
        if not 0<=beta<=1:raise ValueError('beta out of bounds')
        trajectory=base.signals(data,'C4',config)['af']
        sig['af']=beta*sig['af']+(1-beta)*trajectory
    if method=='Q':
        cost,_=conditional_cost(data,config['conditional_neighbors'])
        sig['af']=cost.expand_as(sig['af'])*data['active']
    sig['ac']=sig['ag']-config['failure_penalty']*sig['af']
    sig['scale']=sig['ac'][data['active']].std().clamp_min(.01)
    return sig


def diagnostics(policy,data,sig,method,penalty):
    result=base.diagnostics(policy,data,sig,MAP[method],penalty)
    if method=='Q':result.update(conditional_cost(data,7)[1])
    return result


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
            if method == 'P':
                lg,le,_=loss_parts(ratio,ag[ids],af[ids],ac[ids],method,config['failure_penalty'],config['ppo_clip'])
                gg=torch.autograd.grad(lg.mean()/sig['scale'],actor,retain_graph=True)
                ge=torch.autograd.grad(le.mean()/sig['scale'],actor,retain_graph=True)
                projected,_,_=project(flatten(gg),flatten(ge))
                (critic_loss-config['entropy']*dist.entropy().sum(-1).mean()).backward()
                offset=0
                for parameter,goal_gradient in zip(actor,gg):
                    exclusion=projected[offset:offset+parameter.numel()].reshape_as(parameter)
                    offset+=parameter.numel()
                    addition=-(goal_gradient+config['failure_penalty']*exclusion)
                    parameter.grad=addition if parameter.grad is None else parameter.grad+addition
            else:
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
