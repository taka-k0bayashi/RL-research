"""Independent nonterminal near-boundary cost in sparse-goal E1 dynamics."""
import torch
from studies.reward_design.risky_corridor.sparse_shaping.environment import SparseCorridor


def danger_transition(active, deviation, previous, ever, boundary):
    danger=active & (deviation.abs()>boundary)
    entry=danger & ~previous
    first=danger & ~ever
    return danger, entry, first, ever|danger


class IntegratedCorridor(SparseCorridor):
    def __init__(self,count,seed,cfg,device='cuda:0'):
        self.boundary=cfg['danger_boundary']
        super().__init__(count,seed,'S2',cfg,device)

    def reset(self,randomize=True):
        obs=super().reset(randomize)
        self.in_danger=torch.zeros(self.count,device=self.device,dtype=torch.bool)
        self.ever_danger=self.in_danger.clone(); self.extra=[]
        return obs

    def step(self,action):
        obs,reward,info=super().step(action)
        self.in_danger,entry,first,self.ever_danger=danger_transition(
            info['active'],self.d/self.half_width,self.in_danger,self.ever_danger,self.boundary)
        reward=reward.clone(); reward[:,2]=first.float()
        # Record every entry and offroad independently from one-per-episode cost.
        info.update(danger_first=first,danger_entry=entry,danger=self.in_danger)
        self.extra.append(torch.stack([info['failed'].float(),entry.float(),self.in_danger.float()],-1))
        return obs,reward,info


@torch.no_grad()
def evaluate(policy,count,seed,cfg,noise=1.,controller_speed=None):
    env=IntegratedCorridor(count,seed,cfg); obs=env.reset()
    gen=torch.Generator(device='cuda:0').manual_seed(seed+900000)
    totals=torch.zeros(count,3,device='cuda:0'); length=totals[:,0].clone(); maximum=length.clone()
    offroad=length.clone(); entries=length.clone(); danger_steps=length.clone()
    for _ in range(env.horizon):
        if controller_speed is not None:
            turn=env.curvature*env.v-cfg.get('controller_lateral_gain',2.)*env.d-cfg.get('controller_heading_gain',3.)*env.heading_error
            action=torch.stack([((controller_speed-env.v)/(env.acceleration*env.dt)).clamp(-1,1),turn/env.turn_rate],-1).clamp(-1,1)
        else:
            dist=policy.distribution(obs)
            action=(dist.mean+noise*dist.stddev*torch.randn(dist.mean.shape,device='cuda:0',generator=gen)).tanh()
        obs,reward,info=env.step(action); totals+=reward; length+=info['active']
        maximum=torch.maximum(maximum,env.d.abs()/env.half_width*info['active'])
        offroad+=info['failed']; entries+=info['danger_entry']; danger_steps+=info['danger']
    result=dict(episodes=count,success_count=int(totals[:,0].sum()),success=float(totals[:,0].mean()),
                cost_count=int(totals[:,2].sum()),cost=float(totals[:,2].mean()),
                success_and_cost_count=int(((totals[:,0]>0)&(totals[:,2]>0)).sum()),
                offroad_count=int(offroad.sum()),offroad=float(offroad.mean()),danger_entries=int(entries.sum()),
                danger_steps=int(danger_steps.sum()),executed_steps=int(length.sum()),max_auxiliary_residual=float(totals[:,1].abs().max()))
    assert ((totals[:,2]==0)|(totals[:,2]==1)).all() and result['max_auxiliary_residual']<2e-6
    return result,maximum.cpu().numpy()
