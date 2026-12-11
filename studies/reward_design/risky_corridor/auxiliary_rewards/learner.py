"""Time-aware component critics; auxiliary reward is removed at the Actor input."""
import copy
import torch
from studies.reward_design.risky_corridor.safety_timing import learner as prior
from studies.reward_design.risky_corridor.signal_ablation.learner import gae,surrogate


def weight(method,initial,step,cfg):
    if not 1<=step<=cfg['updates']+cfg['retention_updates']:raise ValueError(step)
    if step>cfg['updates'] or method=='H0':return 0.
    if method=='H1':return initial
    if method=='H2':return initial*(cfg['updates']-step)/max(1,cfg['updates']-1)
    if method=='H3':return initial if step<=cfg['removal_step'] else 0.
    raise ValueError(method)


class AuxiliaryPolicy(prior.Policy):
    def __init__(self):
        super().__init__()
        self.auxiliary_critic=copy.deepcopy(self.failure_critic)


@torch.no_grad()
def collect(policy,env):
    # Only the auxiliary channel changes; dynamics, goal and failure stay intact.
    data=prior.collect(policy,env)
    # Observation d is pre-action; recompute post-action H in the wrapper below.
    x=torch.cat([data['obs'],data['remaining'][...,None]],-1)
    data['vh']=policy.auxiliary_critic(x).squeeze(-1)
    return data


class AuxiliaryEnvironment:
    def __init__(self,env):self.env=env
    def __getattr__(self,name):return getattr(self.env,name)
    def step(self,action):
        obs,reward,info=self.env.step(action)
        reward=reward.clone()
        reward[:,1]=-(self.env.d/self.env.half_width).square()*info['active']/self.env.horizon
        return obs,reward,info


def update(policy,actor_optimizer,critic_optimizer,data,alpha,cfg):
    mask=data['active'];ag,tg,_=gae(data['reward'][:,:,0],data['vg'],mask,cfg['gae_lambda'])
    ah,th,_=gae(data['reward'][:,:,1],data['vh'],mask,cfg['gae_lambda'])
    ac=ag+alpha*ah;scale=ac[mask].std().clamp_min(.01)
    obs=data['obs'][mask];latent=data['latent'][mask];old=data['logp'][mask]
    x=torch.cat([obs,data['remaining'][mask][:,None]],-1)
    a=ac[mask];g=tg[mask];h=th[mask];params=prior.actor_parameters(policy)
    start=prior.flatten(params).clone();stats=[]
    with torch.no_grad():
        action=policy.actor(obs).tanh().mean(0)
        summary=dict(alpha=float(alpha),auxiliary=float(data['reward'][:,:,1].sum(0).mean()),
            goal_advantage_std=float(ag[mask].std()),auxiliary_advantage_std=float(ah[mask].std()),scale=float(scale),
            acceleration_mean=float(action[0]),turn_mean=float(action[1]),
            acceleration_log_std=float(policy.log_std[0]),turn_log_std=float(policy.log_std[1]))
    for _ in range(cfg['epochs']):
        for ids in torch.randperm(len(a),device=a.device).split(cfg['minibatch_size']):
            dist=policy.distribution(obs[ids]);logp=dist.log_prob(latent[ids]).sum(-1)
            ratio=(logp-old[ids]).exp()
            objective=surrogate(ratio,a[ids],cfg['ppo_clip']).mean()/scale
            vg=policy.critic(x[ids]).squeeze(-1);vh=policy.auxiliary_critic(x[ids]).squeeze(-1)
            goal_loss=.5*(vg-g[ids]).square().mean();aux_loss=.5*(vh-h[ids]).square().mean()
            actor_optimizer.zero_grad();critic_optimizer.zero_grad()
            (-objective-cfg['entropy']*dist.entropy().sum(-1).mean()+goal_loss+aux_loss).backward()
            an=torch.nn.utils.clip_grad_norm_(params,cfg['actor_clip'])
            gn=torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),cfg['critic_clip'])
            hn=torch.nn.utils.clip_grad_norm_(policy.auxiliary_critic.parameters(),cfg['critic_clip'])
            actor_optimizer.step();critic_optimizer.step()
            stats.append(torch.stack([an,gn,hn,((ratio-1)-(logp-old[ids])).mean()]))
    delta=prior.flatten(params)-start
    summary.update(zip(['actor_grad_norm','goal_critic_grad_norm','auxiliary_critic_grad_norm','policy_kl'],torch.stack(stats).mean(0).cpu().tolist()))
    summary['delta_norm']=float(delta.norm())
    return summary,delta
