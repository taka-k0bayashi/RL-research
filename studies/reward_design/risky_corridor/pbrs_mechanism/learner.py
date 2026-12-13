"""Separate Actor bootstrap choices from a fixed auxiliary Critic target."""
import torch
from studies.reward_design.risky_corridor.auxiliary_rewards import learner as old
from studies.reward_design.risky_corridor.sparse_shaping.environment import SparseCorridor
Policy=old.AuxiliaryPolicy
actor_parameters=old.prior.actor_parameters
flatten=old.prior.flatten
gae=old.gae


class PotentialCorridor(SparseCorridor):
    def reset(self,randomize=True):
        self.pre=[];self.post=[]
        return super().reset(randomize)
    def step(self,action):
        obs,reward,info=super().step(action)
        self.pre.append(info['phi_before']);self.post.append(info['phi_after'])
        return obs,reward,info


@torch.no_grad()
def collect(policy,env):
    data=old.collect(policy,env)
    data['phi']=torch.stack(env.pre);data['next_phi']=torch.stack(env.post)
    return data


def signals(data,method,cfg,alpha=2.):
    active=data['active'];ag,tg,_=gae(data['reward'][:,:,0],data['vg'],active,cfg['gae_lambda'])
    lam=1. if method in ['P2','P4'] else .95
    value=data['vh'] if method in ['P1','P2'] else -data['phi'] if method=='P5' else torch.zeros_like(data['vh'])
    ah,_,_=gae(data['reward'][:,:,1],value,active,lam)
    raw=float(ah[active].abs().max())
    if method=='P0':ah=torch.zeros_like(ah)
    if method=='P5':
        assert raw<2e-6,raw
        ah=torch.zeros_like(ah)  # exact analytic cancellation after checking raw roundoff
    _,th,_=gae(data['reward'][:,:,1],data['vh'],active,cfg['auxiliary_target_lambda'])
    ac=ag+alpha*ah;scale=ac[active].std().clamp_min(.01)
    return dict(ag=ag,ah=ah,tg=tg,th=th,ac=ac,scale=scale,raw_auxiliary_max=raw,auxiliary_lambda=lam)


def update(policy,actor_optimizer,critic_optimizer,data,method,cfg,alpha=2.):
    sig=signals(data,method,cfg,alpha);mask=data['active'];obs=data['obs'][mask];latent=data['latent'][mask];prev=data['logp'][mask]
    x=torch.cat([obs,data['remaining'][mask][:,None]],-1);a=sig['ac'][mask];g=sig['tg'][mask];h=sig['th'][mask]
    params=actor_parameters(policy);start=flatten(params).clone();stats=[]
    with torch.no_grad():
        error=data['vh']+data['phi']
        info=dict(alpha=float(alpha),auxiliary_lambda=sig['auxiliary_lambda'],auxiliary_target_lambda=cfg['auxiliary_target_lambda'],
            raw_auxiliary_max=sig['raw_auxiliary_max'],auxiliary_signal_mean=float(sig['ah'][mask].mean()),auxiliary_signal_std=float(sig['ah'][mask].std()),
            goal_signal_std=float(sig['ag'][mask].std()),scale=float(sig['scale']),oracle_value_rmse=float(error[mask].square().mean().sqrt()),
            log_std_acceleration=float(policy.log_std[0]),log_std_turn=float(policy.log_std[1]))
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a),device=a.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);logp=dist.log_prob(latent[ids]).sum(-1);ratio=(logp-prev[ids]).exp()
            objective=old.surrogate(ratio,a[ids],cfg['ppo_clip']).mean()/sig['scale']
            vg=policy.critic(x[ids]).squeeze(-1);goal_loss=.5*(vg-g[ids]).square().mean()
            aux_loss=.5*(policy.auxiliary_critic(x[ids]).squeeze(-1)-h[ids]).square().mean() if method in ['P1','P2'] else 0.
            actor_optimizer.zero_grad();critic_optimizer.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+goal_loss+aux_loss).backward()
            an=torch.nn.utils.clip_grad_norm_(params,cfg['actor_clip']);gn=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip'])
            hn=torch.nn.utils.clip_grad_norm_(policy.auxiliary_critic.parameters(),cfg['critic_clip']).to(an.device)
            actor_optimizer.step();critic_optimizer.step()
            stats.append(torch.stack([an,gn,hn,((ratio-1)-(logp-prev[ids])).mean()]))
    delta=flatten(params)-start;info['delta_norm']=float(delta.norm())
    info.update(zip(['actor_grad_norm','goal_critic_grad_norm','auxiliary_critic_grad_norm','policy_kl'],torch.stack(stats).mean(0).cpu().tolist()))
    return info,delta
