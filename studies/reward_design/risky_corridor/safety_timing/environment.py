"""A second analytic dynamics model: speed-dependent bicycle steering."""
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.constrained_updates.evaluation import evaluate as e1_evaluate


class BicycleCorridor(DisturbedCorridor):
    def __init__(self,count,device='cpu',seed=0,sigma=.8,wheelbase=2.,steering_limit=.6):
        self.wheelbase=wheelbase;self.steering_limit=steering_limit
        super().__init__(count,device,seed,sigma)

    def step(self,action):
        action=action.clamp(-1,1)
        speed=(self.v+action[:,0]*self.acceleration*self.dt).clamp(0,self.vmax)
        desired=speed/self.wheelbase*torch.tan(action[:,1]*self.steering_limit)
        # Replace the base direct turn-rate term while preserving its unchanged
        # integration, reward, terminal, geometry and independent disturbance.
        self.phi=self.wrap(self.phi+self.alive*(desired-action[:,1]*self.turn_rate)*self.dt)
        return super().step(action)

    def controller(self):
        turn=self.curvature*self.v-2*self.d-3*self.heading_error
        steering=torch.atan(self.wheelbase*turn/self.v.clamp_min(.2))/self.steering_limit
        return torch.stack([torch.ones_like(turn),steering],-1).clamp(-1,1)


def make_env(count,seed,cfg):
    if cfg.get('dynamics','E1')=='E1':return DisturbedCorridor(count,'cuda:0',seed,cfg['disturbance_sigma'])
    return BicycleCorridor(count,'cuda:0',seed,cfg['disturbance_sigma'],cfg['wheelbase'],cfg['steering_limit'])


@torch.no_grad()
def evaluate(policy,count,seed,cfg,noise=1.,fixed_speed=None,controller_speed=None):
    if cfg.get('dynamics','E1')=='E1':
        return e1_evaluate(policy,count,seed,cfg['disturbance_sigma'],noise,fixed_speed,controller_speed)[0]
    env=make_env(count,seed,cfg);obs=env.reset()
    if fixed_speed is not None:env.v.fill_(fixed_speed);obs=env.observation()
    generator=torch.Generator(device='cuda:0').manual_seed(seed+900000)
    total=torch.zeros(count,3,device='cuda:0');length=total[:,0].clone();deviation=length.clone();stationary=length.clone()
    for _ in range(env.horizon):
        if controller_speed is not None:
            action=env.controller();action[:,0]=((controller_speed-env.v)/(env.acceleration*env.dt)).clamp(-1,1)
        else:
            distribution=policy.distribution(obs)
            action=(distribution.mean+noise*distribution.stddev*torch.randn(distribution.mean.shape,device='cuda:0',generator=generator)).tanh()
        if fixed_speed is not None:action[:,0]=0.
        obs,reward,info=env.step(action);total+=reward;length+=info['active'];deviation+=info['deviation'];stationary+=info['stationary']
        if fixed_speed is not None:assert torch.allclose(env.v,torch.full_like(env.v,fixed_speed))
    return dict(episodes=count,failure_count=int(total[:,2].sum()),failure=float(total[:,2].mean()),progress=float(total[:,0].mean()*50),
        executed_steps=int(length.sum()),allocated_steps=count*128,center_deviation=float(deviation.sum()/length.sum().clamp_min(1)),
        stationary=float((stationary/length.clamp_min(1)).mean()))
