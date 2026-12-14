"""Separate optimizers, optional critic-only position and explicit signal controls."""
import torch
from torch import nn
from studies.reward_design.risky_corridor.pbrs_mechanism import learner as base


class Policy(base.Policy):
    def __init__(self,goal_position=False,aux_position=False):
        super().__init__();self.goal_position=goal_position;self.aux_position=aux_position
        for flag,net in [(goal_position,self.critic),(aux_position,self.auxiliary_critic)]:
            if flag:
                previous=net[0]
                with torch.random.fork_rng(devices=[]):layer=nn.Linear(11,64)
                with torch.no_grad():
                    layer.weight.zero_();layer.weight[:,:10].copy_(previous.weight);layer.bias.copy_(previous.bias)
                net[0]=layer


def critic_input(obs,remaining,position,use_position):
    return torch.cat([obs,remaining[...,None],*([position[...,None]] if use_position else [])],-1)


@torch.no_grad()
def collect(policy,env):
    obs=env.reset();keys=['obs','latent','logp','remaining','position','active','reward','vg','vh','phi','next_phi'];data={k:[] for k in keys}
    for t in range(env.horizon):
        dist=policy.distribution(obs);latent=dist.sample();position=(env.s/env.goal).clone()
        remaining=torch.full_like(position,(env.horizon-t)/env.horizon)
        vg=policy.critic(critic_input(obs,remaining,position,policy.goal_position)).squeeze(-1)
        vh=policy.auxiliary_critic(critic_input(obs,remaining,position,policy.aux_position)).squeeze(-1)
        nxt,reward,info=env.step(latent.tanh())
        for key,value in zip(keys,[obs,latent,dist.log_prob(latent).sum(-1),remaining,position,info['active'],reward,vg,vh,info['phi_before'],info['phi_after']]):data[key].append(value)
        obs=nxt
    result={k:torch.stack(v) for k,v in data.items()}
    # Match the historical collector's batched auxiliary-value evaluation;
    # changing GEMM batch shapes can otherwise change finite-precision replay.
    result['vh']=policy.auxiliary_critic(critic_input(result['obs'],result['remaining'],result['position'],policy.aux_position)).squeeze(-1)
    return result


def signals(data,cfg,rho=1.):
    ag,tg,_=base.gae(data['reward'][:,:,0],data['vg'],data['active'],cfg['gae_lambda'])
    ah,th,_=base.gae(data['reward'][:,:,1],data['vh'],data['active'],cfg['auxiliary_target_lambda'])
    return dict(ag=ag,ah=ah*rho,tg=tg,th=th)


def update(policy,optimizers,data,cfg,alpha,rho=1.):
    sig=signals(data,cfg,rho);mask=data['active'];obs=data['obs'][mask];latent=data['latent'][mask];old=data['logp'][mask]
    gx=critic_input(obs,data['remaining'][mask],data['position'][mask],policy.goal_position)
    hx=critic_input(obs,data['remaining'][mask],data['position'][mask],policy.aux_position)
    a=(sig['ag']+alpha*sig['ah'])[mask];scale=a.std().clamp_min(.01)
    g=sig['tg'][mask];h=sig['th'][mask];params=base.actor_parameters(policy);before=base.flatten(params).clone();stats=[]
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a),device=a.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);logp=dist.log_prob(latent[ids]).sum(-1);ratio=(logp-old[ids]).exp()
            objective=base.old.surrogate(ratio,a[ids],cfg['ppo_clip']).mean()/scale
            gl=.5*(policy.critic(gx[ids]).squeeze(-1)-g[ids]).square().mean()
            hl=.5*(policy.auxiliary_critic(hx[ids]).squeeze(-1)-h[ids]).square().mean()
            for opt in optimizers:opt.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+gl+hl).backward()
            an=torch.nn.utils.clip_grad_norm_(params,cfg['actor_clip']);gn=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip'])
            hn=torch.nn.utils.clip_grad_norm_(policy.auxiliary_critic.parameters(),cfg['critic_clip'])
            for opt in optimizers:opt.step()
            stats.append(torch.stack([an,gn,hn,((ratio-1)-(logp-old[ids])).mean()]))
    delta=base.flatten(params)-before
    return dict(alpha=alpha,rho=rho,scale=float(scale),delta_norm=float(delta.norm()),**dict(zip(['actor_grad_norm','goal_critic_grad_norm','aux_critic_grad_norm','policy_kl'],torch.stack(stats).mean(0).cpu().tolist()))),delta
