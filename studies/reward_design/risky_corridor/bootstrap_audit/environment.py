"""Unobserved turn-rate noise, using its own reproducible simulator RNG."""
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor


class DisturbedCorridor(RiskyCorridor):
    def __init__(self,count,device='cpu',seed=0,sigma=.8):
        if sigma<0:raise ValueError('sigma must be nonnegative')
        self.sigma=sigma
        self.noise_generator=torch.Generator(device=device).manual_seed(seed+8000000)
        super().__init__(count,device,seed)

    def step(self,action):
        if self.sigma:
            noise=torch.randn(self.count,device=self.device,generator=self.noise_generator)*self.sigma
            self.phi=self.wrap(self.phi+self.alive*noise*self.dt)
        return super().step(action)
