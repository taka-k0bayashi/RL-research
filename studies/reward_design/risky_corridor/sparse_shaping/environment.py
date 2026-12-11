"""Sparse success objective, on-road goal termination and terminal-corrected PBRS."""
import torch
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor


def components(progress,before,after,active,failed,timeout,deviation,method,goal=60.,horizon=128):
    success=active & ~failed & (after>=goal)
    terminal=active & (success|failed|timeout)
    pre=(before/goal).clamp(0,1)*active
    post=(after/goal).clamp(0,1)*active*(~terminal)
    if method=='S0':aux=torch.zeros_like(progress)
    elif method=='S1':aux=progress/goal
    elif method=='S2':aux=post-pre
    elif method=='S3':aux=-deviation.square()/horizon*active
    else:raise ValueError(method)
    return torch.stack([success.float(),aux*active,failed.float()],-1),success,terminal,pre,post


class SparseCorridor(DisturbedCorridor):
    def __init__(self,count,seed,method,cfg,device='cuda:0'):
        self.method=method;self.goal=cfg['goal_distance']
        super().__init__(count,device,seed,cfg['disturbance_sigma'])
    def step(self,action):
        before=self.s.clone();obs,_,info=super().step(action)
        reward,success,terminal,pre,post=components(info['progress'],before,self.s,info['active'],info['failed'],
            self.t==self.horizon,self.d/self.half_width,self.method,self.goal,self.horizon)
        self.alive&=~terminal
        info.update(success=success,terminal=terminal,phi_before=pre,phi_after=post)
        return obs,reward,info


@torch.no_grad()
def evaluate(policy,count,seed,method,cfg,noise=1.,controller_speed=None):
    env=SparseCorridor(count,seed,method,cfg);obs=env.reset()
    gen=torch.Generator(device='cuda:0').manual_seed(seed+900000)
    totals=torch.zeros(count,3,device='cuda:0');length=totals[:,0].clone();distance=length.clone();dev=length.clone();stationary=length.clone()
    for _ in range(env.horizon):
        if controller_speed is not None:
            action=env.controller();action[:,0]=((controller_speed-env.v)/(env.acceleration*env.dt)).clamp(-1,1)
        else:
            dist=policy.distribution(obs)
            action=(dist.mean+noise*dist.stddev*torch.randn(dist.mean.shape,device='cuda:0',generator=gen)).tanh()
        obs,reward,info=env.step(action);totals+=reward;length+=info['active'];distance+=info['progress'];dev+=info['deviation'];stationary+=info['stationary']
    return dict(episodes=count,success_count=int(totals[:,0].sum()),success=float(totals[:,0].mean()),failure_count=int(totals[:,2].sum()),
        failure=float(totals[:,2].mean()),auxiliary=float(totals[:,1].mean()),max_auxiliary_residual=float(totals[:,1].abs().max()) if method=='S2' else 0.,
        progress=float(distance.mean()),executed_steps=int(length.sum()),center_deviation=float(dev.sum()/length.sum().clamp_min(1)),stationary=float((stationary/length.clamp_min(1)).mean()))
