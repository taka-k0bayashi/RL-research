"""Separate closed-loop response from holding the first learned action fixed."""
import json
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy
from rl_lab.algorithms.correlated_car_policy import CorrelatedPolicy
from run_correlated import DeterministicView
from run_learning import CurveEnvironment, probe


class RecordedView(DeterministicView):
    def __init__(self, policy):
        super().__init__(policy)
        self.actions = []

    def action(self, latent):
        result = self.policy.action(latent)
        self.actions.append(result.detach().cpu().numpy()[0])
        return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    torch.manual_seed(0)
    initial = Policy().to('cuda')
    saved = torch.load('runs/car-racing-correlated-100k-G/checkpoint.pt', map_location='cpu', weights_only=True)
    trained = CorrelatedPolicy(.99).to('cuda')
    trained.load_state_dict(saved['policy'])
    records, paths = [], {}
    for name, policy in (('initial', initial), ('AR099_G', trained)):
        for start in (.125, .875, .75):
            env = CurveEnvironment(start_fraction=start)
            try:
                recorded = RecordedView(policy)
                result, path = probe.run_episode(env, recorded)
                records.append({'policy': name, 'start': start, 'control': 'closed_loop',
                                'steer_std': float(np.std(np.array(recorded.actions)[:, 0])), **result})
                paths[f'{name}_{start}_closed_loop'] = path
                initial_action = recorded.actions[0]
                result, path = probe.run_episode(env, action=initial_action)
                records.append({'policy': name, 'start': start, 'control': 'fixed_first_action', 'steer_std': 0., **result})
                paths[f'{name}_{start}_fixed_first_action'] = path
            finally:
                env.close()
    probe.write_csv(root / 'data/open_loop_comparison.csv', records)
    np.savez_compressed(root / 'data/open_loop_paths.npz', **paths)
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
