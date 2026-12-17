"""PPO with the frozen baseline algorithm and an explicit environment factory."""
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from .environment import CostTerrainA2


class Collector(base.Collector):
    def __init__(self,policy,cfg,seed,rough,cost,coefficient):
        self.policy=policy;self.cfg=cfg;self.seed=seed;self.steps=0;self.episodes=[];self.serial=0
        self.envs=[CostTerrainA2(base.options(cfg),rough,cost,coefficient) for _ in range(cfg['environments'])]
        self.obs=np.stack([e.reset(seed*100000+i) for i,e in enumerate(self.envs)])
        self.remaining=np.ones(len(self.envs),dtype=np.float32)
        self.acc=[dict(steps=0,goal=0.,weighted=0.,squared_error=0.,distance=0.,danger_steps=0) for _ in self.envs]
        policy.observe(torch.as_tensor(self.obs,device='cuda'))
