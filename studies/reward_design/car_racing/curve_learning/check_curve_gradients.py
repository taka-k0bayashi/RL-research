"""Same-experience gradient and isolated-step checks at a frozen curve policy."""
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.correlated_car_policy import CorrelatedPolicy, collect_correlated
from run_correlated import DeterministicView
from run_learning import CurveEnvironment, evaluate, json_write, probe


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parent
    data = root / 'data'
    data.mkdir(exist_ok=True)
    checkpoint_path = Path('runs/car-racing-correlated-100k-F/checkpoint.pt')
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert saved['steps'] == 100000
    policy = CorrelatedPolicy(.99).to('cuda')
    policy.load_state_dict(saved['policy'])
    original = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    calibration_path = Path('runs/car-racing-curve-controls-100k/ppo_G_seed0/episodes.csv')
    with calibration_path.open(newline='') as file:
        calibration = [r for r in csv.DictReader(file) if r['budget_cutoff'] != 'True']
    boundaries = np.quantile([float(r['mean_speed']) for r in calibration], [1/3, 2/3])
    labels = np.array([.125, .875] * 16)
    rows, episode_rows, vectors, scores_archive = [], [], {}, {}
    collections = {}
    for cohort in range(4):
        torch.manual_seed(73000 + cohort)
        envs = [CurveEnvironment(start_fraction=float(s)) for s in labels]
        try:
            episodes, used = collect_correlated(policy, envs, 16384)
        finally:
            for env in envs:
                env.close()
        assert len(episodes) == 32 and all(not e.budget_cutoff for e in episodes)
        metrics = [e.metrics(512) for e in episodes]
        for i, metric in enumerate(metrics):
            episode_rows.append({'cohort': cohort, 'start': labels[i], **metric})
        z = probe.vector_grad(policy, [e.observations for e in episodes], [e.latents for e in episodes])
        scores_archive[str(cohort)] = z
        g, h, f, x = [np.array([m[name] for m in metrics]) for name in
                       ('objective', 'auxiliary_reward', 'failure_rate', 'mean_speed')]
        g_loo = g - (g.sum() - g) / 31
        signals = {'G_raw': g, 'G_LOO': g_loo, 'H_raw': h, 'F_raw': -f}
        for method in ('R0', 'R1', 'R2', 'R3'):
            residual_h, residual_f = h.copy(), -f.copy()
            if method != 'R0':
                residual_h, residual_f = np.zeros(32), np.zeros(32)
                groups = np.digitize(x, boundaries)
                for i in range(32):
                    candidates = np.flatnonzero((labels == labels[i]) & (np.arange(32) != i))
                    if method == 'R2':
                        candidates = candidates[groups[candidates] == groups[i]]
                    elif method == 'R3':
                        candidates = candidates[np.lexsort((candidates, np.abs(x[candidates] - x[i])))[:7]]
                    if len(candidates):
                        residual_h[i] = h[i] - h[candidates].mean()
                        residual_f[i] = f[candidates].mean() - f[i]
            signals['H_' + method] = residual_h
            signals['F_' + method] = residual_f
            signals['exclusion_' + method] = g_loo + 5 * residual_f
            signals['combined_' + method] = g_loo + 2 * residual_h + 5 * residual_f
        grad_g = g_loo @ z / 32
        for name, signal in signals.items():
            gradient = signal @ z / 32
            assert np.isfinite(gradient).all()
            vectors[f'{cohort}_{name}'] = gradient
            collections.setdefault(name, []).append(gradient)
            rows.append({'cohort': cohort, 'signal': name, 'norm': float(np.linalg.norm(gradient)),
                         'cosine_with_G_LOO': probe.cosine(grad_g, gradient),
                         'signal_mean': float(signal.mean()), 'signal_std': float(signal.std()),
                         'failure_episodes': int(f.sum()), 'steps': used})
        print(f'Curve gradient cohort {cohort + 1}/4: failures={int(f.sum())}/32', flush=True)
    np.savez_compressed(data / 'curve_gradient_vectors.npz', **vectors)
    np.savez_compressed(data / 'curve_trajectory_scores.npz', **scores_archive)
    probe.write_csv(data / 'curve_gradient_components.csv', rows)
    probe.write_csv(data / 'curve_gradient_episodes.csv', episode_rows)
    variance = []
    for name, collection in collections.items():
        values = np.stack(collection)
        mean = values.mean(0)
        variance.append({'signal': name, 'mean_gradient_norm': float(np.linalg.norm(mean)),
                         'covariance_trace': float(np.sum((values - mean) ** 2) / 3),
                         'cosine_mean_with_G_LOO': probe.cosine(np.mean(collections['G_LOO'], axis=0), mean)})
    probe.write_csv(data / 'curve_gradient_variance.csv', variance)
    updates = []
    for name in ('unchanged', 'exclusion_R0', 'exclusion_R1', 'exclusion_R2', 'exclusion_R3',
                 'combined_R0', 'combined_R1', 'combined_R2', 'combined_R3'):
        clone = copy.deepcopy(policy)
        change = 0.
        if name != 'unchanged':
            gradient = np.mean(collections[name], axis=0)
            direction = gradient * (.001 / max(np.linalg.norm(gradient), 1e-30))
            offset = 0
            with torch.no_grad():
                for parameter in [*clone.actor.parameters(), clone.log_std]:
                    size = parameter.numel()
                    parameter.add_(torch.as_tensor(direction[offset:offset + size], dtype=parameter.dtype, device='cuda').reshape(parameter.shape))
                    offset += size
            change = float(np.sqrt(sum(float((clone.state_dict()[k] - v).square().sum()) for k, v in original.items())))
        for record in evaluate(DeterministicView(clone), [.125, .875], name):
            updates.append({'parameter_change_norm': change, **record})
    probe.write_csv(data / 'curve_gradient_one_step.csv', updates)
    assert all(torch.equal(value, policy.state_dict()[key]) for key, value in original.items())
    json_write(data / 'curve_gradient_validation.json', {
        'complete': True, 'cohorts': 4, 'episodes': 128, 'device': 'cuda:0',
        'frozen_policy': str(checkpoint_path), 'frozen_checkpoint_sha256': probe.digest(checkpoint_path),
        'calibration_source': str(calibration_path), 'calibration_sha256': probe.digest(calibration_path),
        'speed_boundaries': boundaries.tolist(), 'condition_on_start': True,
        'failure_episodes': sum(float(r['failure_rate']) for r in episode_rows),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_policy_unchanged': True, 'updates_on_clones_only': True})


if __name__ == '__main__':
    main()
