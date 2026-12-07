"""Independent E1 evaluation, including interventions on prescribed body speed."""
import torch
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor


@torch.no_grad()
def evaluate(policy,count,seed,sigma,noise=1.,fixed_speed=None,controller_speed=None):
    env=DisturbedCorridor(count,'cuda:0',seed,sigma);obs=env.reset()
    if fixed_speed is not None:
        env.v.fill_(fixed_speed);obs=env.observation()
    generator=torch.Generator(device='cuda:0').manual_seed(seed+900000)
    total=torch.zeros(count,3,device='cuda:0');length=total[:,0].clone()
    deviations=length.clone();stationary=length.clone()
    for _ in range(env.horizon):
        if controller_speed is not None:
            action=env.controller();action[:,0]=((controller_speed-env.v)/(env.acceleration*env.dt)).clamp(-1,1)
        else:
            dist=policy.distribution(obs)
            action=(dist.mean+noise*dist.stddev*torch.randn(dist.mean.shape,device='cuda:0',generator=generator)).tanh()
        if fixed_speed is not None:action[:,0]=0.
        obs,reward,info=env.step(action)
        total+=reward;length+=info['active'];deviations+=info['deviation'];stationary+=info['stationary']
        if fixed_speed is not None:
            assert torch.allclose(env.v,torch.full_like(env.v,fixed_speed))
    def group(mask):
        return dict(episodes=int(mask.sum()),failure_count=int(total[mask,2].sum()),
            failure=float(total[mask,2].mean()),progress=float(total[mask,0].mean()*50),
            executed_steps=int(length[mask].sum()),allocated_steps=int(mask.sum())*128,
            center_deviation=float(deviations[mask].sum()/length[mask].sum().clamp_min(1)),
            stationary=float((stationary[mask]/length[mask].clamp_min(1)).mean()))
    return group(torch.ones(count,device='cuda:0',dtype=torch.bool)),[
        dict(course=c,**group(env.course==c)) for c in range(5)]
