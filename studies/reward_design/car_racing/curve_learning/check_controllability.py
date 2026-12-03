"""Verify that the chosen curve can be followed by state feedback, not speed alone."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run_learning import CurveEnvironment


def main():
    root = Path(__file__).resolve().parent
    (root / 'data').mkdir(exist_ok=True)
    results, paths = [], {}
    for start in (.125, .875):
        for lookahead in (0, 1):
            for target_speed in (5., 10.):
                env = CurveEnvironment(start_fraction=start)
                try:
                    observation = env.reset()
                    progress, stationary, deviations, rewards, actions, path = [], [], [], [], [], []
                    while True:
                        forward, left = observation[6 + 2 * lookahead:8 + 2 * lookahead] * 40
                        steering = -np.arctan2(2 * 3.24 * left, forward * forward + left * left)
                        speed = observation[0] * 50
                        gas = np.clip(.15 * (target_speed - speed), 0., .5)
                        brake = np.clip(.1 * (speed - target_speed), 0., .5)
                        action = np.array([np.clip(steering, -.4, .4), gas, brake])
                        path.append([*env.environment.car.hull.position])
                        result = env.step(action)
                        progress.append(result.progress)
                        stationary.append(result.stationary)
                        deviations.append(result.center_deviation)
                        rewards.append([result.reward.objective, result.reward.auxiliary, result.reward.exclusion])
                        actions.append(action)
                        observation = result.observation
                        if result.terminated or result.truncated:
                            break
                    results.append({'start': start, 'lookahead_m': 5 if lookahead == 0 else 10,
                                    'target_speed': target_speed, 'progress': float(sum(progress)),
                                    'failure': float(np.sum(rewards, axis=0)[2]), 'length': len(progress),
                                    'stationary_rate': float(np.mean(stationary)),
                                    'mean_deviation': float(np.mean(deviations)),
                                    'steering_std': float(np.std(np.asarray(actions)[:, 0]))})
                    paths[f'{start}_{lookahead}_{target_speed}'] = np.asarray(path)
                finally:
                    env.close()
    with (root / 'data/controller_feasibility.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    np.savez_compressed(root / 'data/controller_paths.npz', **paths)
    print(json.dumps({'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'results': results}, indent=2))


if __name__ == '__main__':
    main()
