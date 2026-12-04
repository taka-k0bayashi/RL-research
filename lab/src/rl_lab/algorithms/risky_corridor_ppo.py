"""Finite-cohort PPO: GAE for progress, trajectory score for failure cost."""
import math
import torch
from torch import nn
from torch.distributions import Normal
from rl_lab.envs.risky_corridor import RiskyCorridor


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(9,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2))
        self.critic=nn.Sequential(nn.Linear(9,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.log_std=nn.Parameter(torch.full((2,),-.5))
        for layer in self.modules():
            if isinstance(layer,nn.Linear):nn.init.orthogonal_(layer.weight,math.sqrt(2));nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight,.01)
    def distribution(self,obs):return Normal(self.actor(obs),self.log_std.clamp(-3,1).exp())


def loo(values,groups=None):
    baseline=torch.zeros_like(values);valid=torch.zeros_like(values,dtype=torch.bool)
    if groups is None:groups=torch.zeros_like(values,dtype=torch.long)
    for group in torch.unique(groups):
        mask=groups==group;n=mask.sum()
        if n>1:baseline[mask]=(values[mask].sum()-values[mask])/(n-1);valid[mask]=True
    return baseline,valid


@torch.no_grad()
def collect(policy,env,deterministic=False,controller=None):
    obs=env.reset();storage={k:[] for k in ['obs','latent','logp','value','reward','active','speed','deviation','stationary']}
    for _ in range(env.horizon):
        dist=policy.distribution(obs);latent=dist.mean if deterministic else dist.sample()
        action=latent.tanh() if controller is None else controller(env)
        value=policy.critic(obs).squeeze(-1);new,reward,info=env.step(action)
        for k,v in [('obs',obs),('latent',latent),('logp',dist.log_prob(latent).sum(-1)),('value',value),('reward',reward),
                    ('active',info['active']),('speed',info['speed']),('deviation',info['deviation']),('stationary',info['stationary'])]:storage[k].append(v)
        obs=new
    return {k:torch.stack(v) for k,v in storage.items()}


def metrics(data,course):
    mask=data['active'];length=mask.sum(0).clamp_min(1);reward=data['reward'].sum(0)
    return dict(progress=reward[:,0]*50,failure=reward[:,2],auxiliary=reward[:,1],
        speed=data['speed'].sum(0)/length,deviation=data['deviation'].sum(0)/length,
        stationary=data['stationary'].sum(0)/length,length=length,course=course)


def advantages(data,method,penalty,dual):
    active=data['active'];values=data['value'];reward=data['reward'][:,:,0]
    carry=torch.zeros_like(values[0]);goal=torch.zeros_like(values)
    for t in range(len(values)-1,-1,-1):
        next_value=values[t+1]*active[t+1] if t+1<len(values) else 0.
        carry=(reward[t]+next_value-values[t]+.95*carry)*active[t]
        goal[t]=carry
    failure=data['reward'][:,:,2].sum(0)
    if method=='R2':
        m=metrics(data,torch.arange(len(failure),device=values.device)%5)
        # Common fixed bands, conditioned on course as well as active-time speed.
        band=torch.bucketize(m['speed'],torch.tensor([.5,1.5,3.],device=values.device))
        base,valid=loo(failure,band*5+m['course']);relative=(failure-base)*valid
    else:base,_=loo(failure);relative=failure-base
    weight=0. if method=='R0' else (dual if method=='R4' else penalty)
    # Relative episode cost multiplies the sum of executed log ratios once.
    # It is not injected into environment rewards or GAE repeatedly.
    return goal,goal+values,relative,weight


def update(policy,optimizer,data,method,penalty,dual,epochs=4):
    goal,targets,cost,weight=advantages(data,method,penalty,dual)
    active=data['active'];n=active.shape[1];scale=goal[active].std().clamp_min(.01)
    mask=active.flatten();obs=data['obs'].flatten(0,1)[mask];latent=data['latent'].flatten(0,1)[mask]
    old=data['logp'].flatten()[mask];a=goal.flatten()[mask];target=targets.flatten()[mask]
    c=cost.expand_as(goal).flatten()[mask];stats=[]
    actor_parameters=[*policy.actor.parameters(),policy.log_std]
    for _ in range(epochs):
        for ids in torch.randperm(len(a),device=a.device).split(1024):
            dist=policy.distribution(obs[ids]);logp=dist.log_prob(latent[ids]).sum(-1)
            ratio=(logp-old[ids]).exp();clipped=ratio.clamp(.8,1.2)
            # Mean executed-step reduction uses one common factor for both terms.
            lg=-torch.minimum(ratio*a[ids],clipped*a[ids]).mean()/scale
            lc=-torch.minimum(ratio*(-c[ids]),clipped*(-c[ids])).mean()/scale
            entropy=dist.entropy().sum(-1).mean()
            critic=.5*(policy.critic(obs[ids]).squeeze(-1)-target[ids]).square().mean()
            optimizer.zero_grad()
            if method=='R3':
                gg=torch.autograd.grad(lg,actor_parameters,retain_graph=True)
                ge=torch.autograd.grad(lc,actor_parameters,retain_graph=True)
                dot=sum((x*y).sum() for x,y in zip(gg,ge));norm=sum(x.square().sum() for x in gg)
                coefficient=dot.clamp_max(0)/norm.clamp_min(1e-20)
                (critic-.001*entropy).backward()
                for p,x,y in zip(actor_parameters,gg,ge):p.grad=(p.grad if p.grad is not None else 0)+x+weight*(y-coefficient*x)
            else:(lg+weight*lc+critic-.001*entropy).backward()
            grad=torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step()
            with torch.no_grad():stats.append(torch.stack([((ratio-1)-(logp-old[ids])).mean(),((ratio-1).abs()>.2).float().mean(),grad]))
    if method=='R4':dual=max(0.,dual+.1*(float(data['reward'][:,:,2].sum(0).mean())-.05))
    return dict(zip(['kl','clip_fraction','gradient_norm'],torch.stack(stats).mean(0).cpu().tolist())),dual
