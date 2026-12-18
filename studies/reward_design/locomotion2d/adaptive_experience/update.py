import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base


@torch.no_grad()
def observe(policy,raw,weights):
    if torch.all(weights==1):policy.observe(raw);return
    x=raw.reshape(-1,raw.shape[-1]);w=weights.reshape(-1)
    count=w.sum();mean=(x*w[:,None]).sum(0)/count
    var=((x-mean).square()*w[:,None]).sum(0)/count
    difference=mean-policy.obs_mean;total=policy.obs_count+count
    merged=(policy.obs_var*policy.obs_count+var*count+difference.square()*policy.obs_count*count/total)/total
    policy.obs_mean.add_(difference*count/total);policy.obs_var.copy_(merged);policy.obs_count.copy_(total)


def update(policy,optimizer,data,cfg):
    w=data['importance'].flatten()
    if torch.all(w==1):return dict(**base.update(policy,optimizer,data,cfg),importance_ess=float(len(w)),weighted_mass=float(w.mean()))
    assert abs(w.mean().item()-1)<1e-5
    obs=data['obs'].flatten(0,1);remaining=data['remaining'].flatten();actions=data['actions'].flatten(0,1)
    logp=data['logp'].flatten();advantages=data['advantages'].flatten();targets=data['targets'].flatten()
    mean=(w*advantages).sum()/w.sum();var=(w*(advantages-mean).square()).sum()/w.sum()
    advantages=(advantages-mean)/var.sqrt().clamp_min(1e-8)
    parameters=[*policy.actor.parameters(),policy.log_std]
    before=torch.cat([p.detach().flatten() for p in parameters]).clone();kls=[];clips=[]
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(obs),device='cuda').split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);new=dist.log_prob(actions[ids]).sum(-1);ratio=(new-logp[ids]).exp()
            surrogate=torch.minimum(ratio*advantages[ids],ratio.clamp(1-cfg['ppo_clip'],1+cfg['ppo_clip'])*advantages[ids])
            # Full-batch mean importance is1; do not introduce per-minibatch self-normalization.
            loss=-(w[ids]*surrogate).mean()-cfg['entropy']*(w[ids]*dist.entropy().sum(-1)).mean()
            loss+=.5*(w[ids]*(policy.value(obs[ids],remaining[ids])-targets[ids]).square()).mean()
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,.5);torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),.5);optimizer.step()
            kls.append(float((w[ids]*((ratio-1)-(new-logp[ids]))).mean().detach()))
            clips.append(float((w[ids]*(abs(ratio-1)>cfg['ppo_clip']).float()).mean().detach()))
    after=torch.cat([p.detach().flatten() for p in parameters])
    return dict(actor_delta_norm=float((after-before).norm()),approximate_kl=float(np.mean(kls)),clip_fraction=float(np.mean(clips)),
        importance_ess=float((w.sum().square()/w.square().sum()).item()),weighted_mass=float(w.mean()))
