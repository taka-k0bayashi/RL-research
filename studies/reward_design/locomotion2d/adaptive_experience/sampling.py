import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from studies.reward_design.locomotion2d.terrain_energy.learner import Collector
from studies.reward_design.locomotion2d.terrain_robustness.environment import AmplitudeA2

MU=np.array([6.,5.,5.])/16
CASES=['flat','rough1','rough3']


def allocate(successes,totals):
    successes=np.asarray(successes);totals=np.asarray(totals)
    assert np.all(successes>=0) and np.all(successes<=totals)
    probability=(successes+1)/(totals+2)
    difficulty=probability*(1-probability);desired=.5*MU+.5*difficulty/difficulty.sum()
    counts=np.ceil(.5*16*MU).astype(int)
    while counts.sum()<16:counts[np.argmax(desired*16-counts)]+=1
    assert counts.sum()==16 and np.all(counts>=np.array([3,3,3]))
    return counts,probability,desired


class RecordedA2(AmplitudeA2):
    def __init__(self,options,amplitude,case):
        super().__init__(options,amplitude);self.case_id=case;self.completed=[];self.steps_in_episode=0;self.error=0.

    def reset(self,seed):
        self.steps_in_episode=0;self.error=0.
        return super().reset(seed)

    def step_detailed(self,action):
        result=super().step_detailed(action);_,_,terminated,truncated,info=result
        self.steps_in_episode+=1;self.error+=(info['forward_velocity']-1.)**2
        if terminated or truncated:
            success=bool(not terminated and info['position']>=5 and np.sqrt(self.error/self.steps_in_episode)<=.5)
            self.completed.append(dict(case=self.case_id,success=success,length=self.steps_in_episode))
        return result


class AllocationCollector(Collector):
    def __init__(self,policy,cfg,seed,counts,method,coefficient):
        self.policy=policy;self.cfg=cfg;self.seed=seed;self.steps=0;self.episodes=[];self.serial=0
        self.counts=np.asarray(counts,dtype=int);assert self.counts.sum()==16 and np.all(self.counts>0)
        self.q=self.counts/16.;self.ids=np.repeat(np.arange(3),self.counts)
        self.envs=[RecordedA2(base.options(cfg),[0.,.01,.03][i],int(i)) for i in self.ids]
        flat_mass=self.q[0] if method in ['P1','P3'] else MU[0]
        for env in self.envs:
            env.cost_kind='work';env.coefficient=coefficient/flat_mass if env.case_id==0 else 0.
        self.obs=np.stack([e.reset(seed*100000+i) for i,e in enumerate(self.envs)])
        self.remaining=np.ones(16,dtype=np.float32)
        self.acc=[dict(steps=0,goal=0.,weighted=0.,squared_error=0.,distance=0.,danger_steps=0) for _ in self.envs]
        policy.observe(torch.as_tensor(self.obs,device='cuda'))
        self.weights=(MU/self.q)[self.ids] if method in ['P2','P4'] else np.ones(16)
        if method in ['P2','P4']:assert abs(float(self.weights.mean())-1.)<1e-12

    def collect(self,method):
        batch,info=super().collect(method)
        batch['importance']=torch.tensor(self.weights,device='cuda',dtype=torch.float32).expand(self.cfg['rollout_steps'],-1)
        return batch,info
