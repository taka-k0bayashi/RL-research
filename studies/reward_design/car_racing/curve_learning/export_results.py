"""Archive bounded learning controls without copying model weights into Git."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy
from rl_lab.algorithms.correlated_car_policy import CorrelatedPolicy
from run_learning import CurveEnvironment, evaluate


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    repo = next(p for p in root.parents if (p / 'lab/pyproject.toml').is_file())
    data, figures = root / 'data', root / 'figures'
    data.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    jobs = {('iid', 'G'): repo / 'runs/car-racing-curve-controls-100k/ppo_G_seed0',
            ('iid', 'F'): repo / 'runs/car-racing-curve-controls-100k/ppo_F_seed0',
            ('AR099', 'G'): repo / 'runs/car-racing-correlated-100k-G',
            ('AR099', 'F'): repo / 'runs/car-racing-correlated-100k-F'}
    summary_rows, checkpoint_rows, signal_rows, endpoint_rows, action_rows, holdout_rows = [], [], [], [], [], []
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for endpoint policy checks')
    torch.manual_seed(0)
    initial_policy = Policy().to('cuda')
    initial_holdout = evaluate(initial_policy, [.25, .375, .5, .625, .75], 'initial_holdout')
    holdout_lookup = {r['start']: r for r in initial_holdout}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for (exploration, method), run in jobs.items():
        summary = json.loads((run / 'summary.json').read_text())
        assert summary['complete'] and summary['steps'] == 100000 and summary['device'] == 'cuda:0'
        assert summary['actor_change_L2_this_execution'] > 0
        for path, expected in summary['source_sha256'].items():
            assert digest(repo / path) == expected
        source_manifest = json.loads((run / 'manifest.json').read_text())
        for path, expected in source_manifest['sha256'].items():
            assert digest(run / path) == expected
        tag = exploration + '_' + method
        destination = data / tag
        destination.mkdir(exist_ok=True)
        for name in ('protocol.json', 'summary.json', 'evaluation.csv', 'diagnostics.csv', 'exploration.json'):
            if (run / name).exists():
                shutil.copy2(run / name, destination / name)
        with (run / 'episodes.csv').open('rb') as source, gzip.open(destination / 'episodes.csv.gz', 'wb') as target:
            shutil.copyfileobj(source, target)
        episodes = read_csv(run / 'episodes.csv')
        assert sum(int(float(e['length'])) for e in episodes) == 100000
        evaluation = read_csv(run / 'evaluation.csv')
        initials = {float(r['start']): r for r in evaluation if r['evaluation'] == 'initial'}
        for result in summary['final']:
            start = result['start']
            summary_rows.append({'exploration': exploration, 'method': method, 'seed': 0,
                                 'steps': 100000, 'start': start,
                                 'initial_progress': float(initials[start]['progress']),
                                 'final_progress': result['progress'],
                                 'progress_change': result['progress'] - float(initials[start]['progress']),
                                 'initial_failure': float(initials[start]['failure']), 'final_failure': result['failure'],
                                 'stationary_rate': result['stationary_rate'],
                                 'training_failures': summary['training_failures'],
                                 'training_seconds': summary['elapsed_seconds']})
        checkpoint_rows.append({'exploration': exploration, 'method': method, 'seed': 0,
                                'path': str((run / 'checkpoint.pt').relative_to(repo)).replace('\\', '/'),
                                'sha256': digest(run / 'checkpoint.pt'),
                                'bytes': (run / 'checkpoint.pt').stat().st_size,
                                'actor_change_L2': summary['actor_change_L2_this_execution']})
        state = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=True)['policy']
        std = state['log_std'].clamp(-5, 2).exp().numpy()
        for index, name in enumerate(('steer', 'gas', 'brake')):
            endpoint_rows.append({'exploration': exploration, 'method': method, 'action': name,
                                  'latent_std': float(std[index]),
                                  'conditional_innovation_std': float(std[index] * (np.sqrt(1-.99**2) if exploration == 'AR099' else 1.))})
        endpoint_policy = (CorrelatedPolicy(.99) if exploration == 'AR099' else Policy()).to('cuda')
        endpoint_policy.load_state_dict(state)
        for fraction in (.125, .875):
            env = CurveEnvironment(start_fraction=fraction)
            try:
                observation = env.reset()
            finally:
                env.close()
            if exploration == 'AR099':
                observation = np.r_[observation, np.zeros(20)].astype(np.float32)
            with torch.no_grad():
                torch.manual_seed(112233)
                density = endpoint_policy.distribution(torch.as_tensor(observation[None], device='cuda'))
                samples = endpoint_policy.action(density.sample((8192,))).squeeze(1)
                deterministic = endpoint_policy.action(density.mean).squeeze(0)
                for i, name in enumerate(('steer', 'gas', 'brake')):
                    action_rows.append({'exploration': exploration, 'method': method, 'start': fraction, 'action': name,
                                        'deterministic_action': float(deterministic[i]),
                                        'sample_mean': float(samples[:, i].mean()),
                                        'sample_std': float(samples[:, i].std(unbiased=False))})
        for record in summary['holdout']:
            reference = holdout_lookup[record['start']]
            holdout_rows.append({'exploration': exploration, 'method': method, 'start': record['start'],
                                 'initial_progress': reference['progress'], 'final_progress': record['progress'],
                                 'progress_change': record['progress'] - reference['progress'],
                                 'initial_failure': reference['failure'], 'final_failure': record['failure'],
                                 'stationary_rate': record['stationary_rate']})
        for iteration in sorted({int(e['iteration']) for e in episodes}):
            for start in (.125, .875):
                members = [e for e in episodes if int(e['iteration']) == iteration and float(e['start']) == start
                           and e['budget_cutoff'] != 'True']
                if not members:
                    continue
                failure = np.array([float(e['failure_rate']) for e in members])
                signal_rows.append({'exploration': exploration, 'method': method, 'iteration': iteration,
                                    'start': start, 'completed_episodes': len(members),
                                    'failure_mean': float(failure.mean()), 'failure_variance': float(failure.var()),
                                    'speed_min': min(float(e['mean_speed']) for e in members),
                                    'speed_max': max(float(e['mean_speed']) for e in members)})
        for index, metric in enumerate(('progress', 'failure')):
            points = sorted({int(r['steps']) for r in evaluation if r['evaluation'] in ('initial', 'current', 'final')})
            values = []
            for step in points:
                candidates = [r for r in evaluation if int(r['steps']) == step and r['evaluation'] in ('initial', 'current', 'final')]
                values.append(np.mean([float(r[metric]) for r in candidates]))
            axes[index].plot(points, values, marker='o', label=tag)
            axes[index].set(xlabel='Environment steps', ylabel=metric, title=f'Curve starts, seed0: {metric}')
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    figure.savefig(figures / 'curve_learning.png', dpi=160)
    plt.close(figure)
    for name, rows in (('learning_comparison.csv', summary_rows), ('checkpoints.csv', checkpoint_rows),
                       ('failure_signal_availability.csv', signal_rows), ('policy_endpoint_std.csv', endpoint_rows),
                       ('policy_action_endpoint.csv', action_rows), ('holdout_comparison.csv', holdout_rows)):
        with (data / name).open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    gradient = json.loads((data / 'curve_gradient_validation.json').read_text())
    assert gradient['complete'] and gradient['episodes'] == 128 and gradient['original_policy_unchanged']
    assert digest(repo / gradient['frozen_policy']) == gradient['frozen_checkpoint_sha256']
    trajectory_root = repo / 'runs/car-racing-curve-trajectory-controls'
    trajectory_completion = json.loads((trajectory_root / 'completion.json').read_text())
    assert trajectory_completion['complete'] and trajectory_completion['jobs'] == 5
    trajectory_rows = []
    for method in ('G', 'R0', 'R1', 'R2', 'R3'):
        run = trajectory_root / method
        target = data / ('trajectory_' + method)
        target.mkdir(exist_ok=True)
        summary = json.loads((run / 'summary.json').read_text())
        assert summary['complete'] and summary['device'] == 'cuda:0' and summary['steps'] == 16384
        manifest = json.loads((run / 'manifest.json').read_text())
        assert all(digest(run / name) == value for name, value in manifest['sha256'].items())
        for name in ('summary.json', 'protocol.json', 'diagnostics.csv', 'evaluation.csv'):
            shutil.copy2(run / name, target / name)
        with (run / 'episodes.csv').open('rb') as source, gzip.open(target / 'episodes.csv.gz', 'wb') as destination:
            shutil.copyfileobj(source, destination)
        for result in summary['final']:
            trajectory_rows.append({'method': method, 'start': result['start'], 'steps': summary['steps'],
                                    'progress': result['progress'], 'failure': result['failure'],
                                    'stationary_rate': result['stationary_rate'],
                                    'training_failures': summary['training_failures']})
    shutil.copy2(trajectory_root / 'calibration.json', data / 'trajectory_calibration.json')
    with (data / 'trajectory_comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(trajectory_rows[0]))
        writer.writeheader()
        writer.writerows(trajectory_rows)
    completed = {'complete': True, 'learning_jobs': 4, 'new_learning_steps': 400000,
                 'pilot_learning_steps_separate': 32768, 'learning_seeds': [0],
                 'short_trajectory_control_jobs': 5, 'short_trajectory_steps_separate': 81920,
                 'all_additional_learning_steps': 514688,
                 'device': 'cuda:0', 'gradient_episodes': 128,
                 'scope': 'Bounded checks of all supplied review points; scientific hypotheses are not automatically supported.',
                 'limitations': ['One learning seed and 100k steps per condition, not a replicated final comparison.',
                                 'Successful objective-only curve learning has not been assumed.',
                                 'Long conditional-learning comparison requires first establishing learnability.']}
    (data / 'completion.json').write_text(json.dumps(completed, indent=2) + '\n')
    manifest = {'complete': True, 'sha256': {str(p.relative_to(root)).replace('\\', '/'): digest(p)
                for folder in (data, figures) for p in sorted(folder.rglob('*')) if p.is_file()}}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'completion': completed, 'comparison': summary_rows}, indent=2))


if __name__ == '__main__':
    main()
