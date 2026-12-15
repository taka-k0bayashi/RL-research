"""Reward-only views; reuse the frozen A2 dynamics, collector and PPO update."""
from dataclasses import replace
from rl_lab.algorithms import locomotion_ppo as prior

GROUPS={
    'A2':['tracking_lin_vel','lin_vel_z','ang_vel_pitch','orientation'],
    'A3':['tracking_lin_vel','torques','dof_acc','action_rate'],
    'A4':['tracking_lin_vel','dof_pos_limits','collision'],
    'A5':['tracking_lin_vel','feet_air_time'],
}


def terminal_tail(cost,gamma,remaining):
    """Charge the discounted steps AFTER the physical failure step."""
    if remaining<=0:return 0.
    return cost*remaining if gamma==1. else cost*gamma*(1-gamma**remaining)/(1-gamma)


def transform(reward,terminated,remaining,method,cost,gamma):
    if method=='B1':return reward+cost
    if method=='B2' and terminated:return reward-terminal_tail(cost,gamma,remaining)
    if method=='B3':return max(reward,0.)
    return reward


class RewardView:
    def __init__(self,env,method,cost,gamma):
        self.env=env;self.method=method;self.cost=cost;self.gamma=gamma
        if method in GROUPS:
            env.robot=replace(env.robot,reward_weights={k:v if k in GROUPS[method] else 0. for k,v in env.robot.reward_weights.items()})

    def __getattr__(self,name):return getattr(self.env,name)

    def step_detailed(self,action):
        obs,reward,term,trunc,info=self.env.step_detailed(action)
        reward=transform(reward,term,self.env._max_steps-self.env._step_count,self.method,self.cost,self.gamma)
        return obs,reward,term,trunc,info


def collector(policy,cfg,seed,method,cost):
    result=prior.Collector(policy,cfg,seed)
    result.envs=[RewardView(e,method,cost,cfg['gamma']) for e in result.envs]
    return result
