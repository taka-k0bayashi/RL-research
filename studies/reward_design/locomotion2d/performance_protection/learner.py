"""Performance feedback controls; no claim of a constrained-update guarantee."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import torch
from rl_lab.algorithms import locomotion_ppo as base
from rl_lab.envs.robots2d import make_a2

EFFICIENCY = ['torques', 'dof_acc', 'action_rate']


def coefficients(method):
    if method in ['E2']:
        return 1., 0., 0., True
    factor = {'F1': .1, 'F2': .3, 'F3': 1., 'F4': 1., 'F5': .3,
              'E3': .3, 'E4': .3, 'E5': .3}.get(method, 0.)
    return (1/.3 if method == 'F4' else 1.), factor, 0., False


class RewardView:
    def __init__(self, env, controls):
        self.env = env
        self.controls = controls

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step_detailed(self, action):
        obs, _, terminated, truncated, info = self.env.step_detailed(action)
        terms = info['raw_reward_terms']; original = self.env.robot.reward_weights
        goal = terms['tracking_lin_vel'] * self.env.control_dt
        efficiency = -sum(original[k] * terms[k] for k in EFFICIENCY) * self.env.control_dt
        nu, beta, safety, action_only = self.controls
        reward = (goal + original['action_rate'] * terms['action_rate'] * self.env.control_dt
                  if action_only else nu * goal - beta * efficiency - safety * float(terminated))
        return obs, reward, terminated, truncated, info


def stream(policy, cfg, seed, controls):
    result = base.Collector(policy, cfg, seed)
    result.envs = [RewardView(e, controls) for e in result.envs]
    return result


def snapshot(policy, optimizer):
    return dict(policy=deepcopy(policy.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
                torch_rng=torch.get_rng_state().clone(), cuda_rng=torch.cuda.get_rng_state().clone())


def load(policy, optimizer, state):
    policy.load_state_dict(state['policy']); optimizer.load_state_dict(deepcopy(state['optimizer']))
    torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state(state['cuda_rng'])


def feasible(evaluation, floor, rules):
    return (evaluation['success'] >= rules['success_min'] and evaluation['fall_rate'] <= rules['fall_max']
            and evaluation['goal_fraction'] >= floor)


def margin_weight(value, reference, floor, maximum=.3):
    return maximum * float(np.clip((value-floor)/max(reference-floor, 1e-8), 0., 1.))


def dual_step(nu, safety, evaluation, floor, rules):
    return (max(0., nu + rules['dual_goal_rate'] * (floor-evaluation['goal_fraction'])),
            max(0., safety + rules['dual_fall_rate'] * (evaluation['fall_rate']-rules['fall_max'])))
