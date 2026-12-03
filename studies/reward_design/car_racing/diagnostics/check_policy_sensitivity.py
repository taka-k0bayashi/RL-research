"""Small policy-change, geometry and constant-control checks after the audit."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy
from run_audit import ProbeEnvironment, run_episode, write_csv


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    repo = next(p for p in root.parents if (p / 'lab/pyproject.toml').is_file())
    torch.manual_seed(0)
    initial = Policy().to('cuda')
    final = Policy().to('cuda')
    saved = torch.load(repo / 'runs/car-racing-remaining/phase3/combined/jobs/R0/R0/seed-0/checkpoint.pt',
                       map_location='cpu', weights_only=True)
    final.load_state_dict(saved['policy'])
    observations = []
    env = ProbeEnvironment()
    try:
        observation = env.reset()
        for _ in range(512):
            observations.append(observation)
            with torch.no_grad():
                action = initial.action(initial.distribution(torch.as_tensor(observation[None], device='cuda')).mean)[0].cpu().numpy()
            result = env.step(action)
            observation = result.observation
            if result.terminated or result.truncated:
                break
    finally:
        env.close()
    states = torch.as_tensor(np.stack(observations), device='cuda')
    with torch.no_grad():
        p, q = initial.distribution(states), final.distribution(states)
        kl = torch.distributions.kl_divergence(p, q).sum(-1)
        action_difference = (initial.action(p.mean) - final.action(q.mean)).abs()
        parameter_delta = float(torch.sqrt(sum((a - b).square().sum() for a, b in zip(initial.actor.parameters(), final.actor.parameters()))))
    changed = {'initialization_seed': 0, 'frozen_checkpoint': 'combined/R0/seed-0/final',
               'observation_source': 'initial deterministic policy, original start, 512-step maximum',
               'observations': len(observations), 'actor_parameter_change_L2': parameter_delta,
               'gaussian_KL_initial_to_final_mean': float(kl.mean()),
               'mean_absolute_action_change': action_difference.mean(0).cpu().tolist(),
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    assert parameter_delta > 0 and float(kl.mean()) > 0
    (root / 'data/policy_change.json').write_text(json.dumps(changed, indent=2) + '\n')
    sensitivity = []
    for gas in (.2, .5, .8):
        for brake in (.3, .5, .7):
            env = ProbeEnvironment()
            try:
                metrics, _ = run_episode(env, action=np.array([0., gas, brake]))
                sensitivity.append({'gas': gas, 'brake': brake, **metrics})
            finally:
                env.close()
    write_csv(root / 'data/constant_control_sensitivity.csv', sensitivity)
    geometry = []
    for fraction in np.arange(8) / 8:
        env = ProbeEnvironment(start_fraction=float(fraction))
        try:
            env.reset()
            s = env.position_on_track
            i = int(np.searchsorted(env.arc, s, side='right') - 1)
            j = int(np.searchsorted(env.arc, (s + 40) % env.track_length, side='right') - 1)
            a, b = env.edges[i] / env.lengths[i], env.edges[j] / env.lengths[j]
            turn = float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
            geometry.append({'start': float(fraction), 'arc_position': s,
                             'heading_change_40m_radians': turn, 'heading_change_40m_degrees': np.degrees(turn)})
        finally:
            env.close()
    write_csv(root / 'data/start_geometry.csv', geometry)
    print(json.dumps(changed, indent=2))
    print(json.dumps(sensitivity, indent=2))


if __name__ == '__main__':
    main()
