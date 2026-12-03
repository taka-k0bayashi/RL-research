"""Recompute reward-scale and baseline-sensitive gradient comparisons."""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale > 1e-20 else None


def main():
    root = Path(__file__).resolve().parent
    data = root / 'data'
    run = json.loads((data / 'run.json').read_text())
    assert run['complete'] and run['device'] == 'cuda:0'
    episodes = read_csv(data / 'frozen_policy_episodes.csv')
    scores = np.load(data / 'trajectory_scores.npz')
    vectors = np.load(data / 'gradient_vectors.npz')
    comparisons, decomposition, g_centered = [], [], []
    for cohort in range(run['cohorts']):
        selected = [e for e in episodes if int(e['cohort']) == cohort]
        g = np.array([float(e['objective']) for e in selected])
        n = len(g)
        advantage = g - (g.sum() - g) / (n - 1)
        z = scores[str(cohort)]
        gradient = advantage @ z / n
        g_centered.append(gradient)
        for signal in ('H_raw', 'H_R1', 'H_R2', 'H_R3', 'F_raw', 'R0', 'R1', 'R2', 'R3'):
            value = vectors[f'{cohort}_{signal}']
            comparisons.append({'cohort': cohort, 'signal': signal, 'norm': float(np.linalg.norm(value)),
                                'G_LOO_norm': float(np.linalg.norm(gradient)),
                                'cosine_with_G_LOO': cosine(gradient, value),
                                'cosine_with_G_raw': cosine(vectors[f'{cohort}_G_raw'], value)})
        raw, mean, centered = [vectors[f'{cohort}_{name}'] for name in ('R0', 'R0_mean_term', 'R0_centered_term')]
        assert np.allclose(raw, mean + centered)
        decomposition.append({'cohort': cohort, 'R0_norm': float(np.linalg.norm(raw)),
                              'mean_term_norm': float(np.linalg.norm(mean)),
                              'centered_term_norm': float(np.linalg.norm(centered)),
                              'cosine_R0_mean_term': cosine(raw, mean)})
    write_csv(data / 'baseline_sensitive_cosines.csv', comparisons)
    write_csv(data / 'R0_decomposition.csv', decomposition)
    np.save(data / 'G_LOO_vectors.npy', np.stack(g_centered))
    mean_g = np.mean(g_centered, axis=0)
    centered_summary = []
    for signal in ('H_raw', 'H_R1', 'H_R2', 'H_R3', 'R0', 'R1', 'R2', 'R3'):
        parts = np.stack([vectors[f'{c}_{signal}'] for c in range(run['cohorts'])])
        centered_summary.append({'signal': signal, 'mean_gradient_norm': float(np.linalg.norm(parts.mean(0))),
                                 'cosine_of_means_with_G_LOO': cosine(mean_g, parts.mean(0)),
                                 'median_cohort_cosine_with_G_LOO': float(np.median([
                                     cosine(g_centered[c], parts[c]) for c in range(run['cohorts'])]))})
    write_csv(data / 'centered_objective_comparison.csv', centered_summary)

    old = read_csv(root.parent / 'ppo_reward_comparison/data/final_evaluations.csv')
    scales = []
    c = run['track_length'] / 100
    for row in old:
        progress, g, h, f = [float(row[k]) for k in ('progress', 'objective', 'auxiliary_reward', 'failure_rate')]
        original = g + 2 * h - 5 * f
        rescaled = progress / 100 + 2 * h - 5 * f
        preserved = progress / 100 + c * 2 * h - c * 5 * f
        assert np.isclose(preserved, c * original, atol=1e-10)
        scales.append({'method': row['method'], 'seed': row['seed'], 'original_reward': original,
                       'distance100_reward_same_weights': rescaled,
                       'distance100_reward_scaled_weights': preserved,
                       'objective_original': g, 'objective_distance100': progress / 100})
    write_csv(data / 'reward_rescaling.csv', scales)
    summary = []
    for method in ('A', 'B', 'C', 'D'):
        selected = [r for r in scales if r['method'] == method]
        summary.append({'method': method, **{key: float(np.mean([r[key] for r in selected]))
                      for key in ('original_reward', 'distance100_reward_same_weights')}})
    write_csv(data / 'reward_rescaling_summary.csv', summary)

    probes = read_csv(data / 'environment_probes.csv')
    summaries = []
    for speed in (0., 5.):
        for control in ('stop', 'constant_mid', 'constant_gas', 'initial_policy', 'A2_seed0', 'iid_noise', 'AR09_noise'):
            selected = [r for r in probes if r['start'] != 'original' and float(r['initial_speed']) == speed and r['control'] == control]
            if not selected:
                continue
            summaries.append({'initial_speed': speed, 'control': control, 'starts': len(selected),
                              **{name + '_mean': float(np.mean([float(r[name]) for r in selected]))
                                 for name in ('progress', 'failure', 'stationary_rate', 'auxiliary')},
                              'passing_starts': sum(float(r['progress']) >= 20 and float(r['stationary_rate']) <= .2 for r in selected),
                              'failed_but_passed': sum(float(r['failure']) > 0 and float(r['progress']) >= 20
                                                      and float(r['stationary_rate']) <= .2 for r in selected)})
    write_csv(data / 'multi_start_summary.csv', summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    variance = read_csv(data / 'gradient_variance.csv')
    methods = ['R0', 'R1', 'R2', 'R3']
    values = [float(next(r['covariance_trace'] for r in variance if r['signal'] == method)) for method in methods]
    axes[0].bar(methods, values)
    axes[0].set(yscale='log', ylabel='Sample covariance trace (log scale)',
                title='Frozen policy, 4 cohorts of 32 episodes')
    selected_controls = ['constant_mid', 'initial_policy', 'A2_seed0']
    for offset, control in zip([-.25, 0., .25], selected_controls):
        selected = [r for r in probes if r['start'] != 'original' and float(r['initial_speed']) == 0 and r['control'] == control]
        axes[1].bar(np.arange(8) + offset, [float(r['progress']) for r in selected], width=.25, label=control)
    axes[1].set(xticks=np.arange(8), xlabel='Start location (arc fraction / 8)',
                ylabel='Progress', title='Fixed controls vs initial and trained policy')
    axes[1].legend(fontsize=8)
    (root / 'figures').mkdir(exist_ok=True)
    figure.savefig(root / 'figures/audit_comparison.png', dpi=160)
    plt.close(figure)
    # Explicitly record interpretation and validation independently of a process exit.
    checks = {'complete': True, 'cohorts': run['cohorts'], 'gradient_episodes': len(episodes),
              'failure_episodes': sum(float(e['failure_rate']) for e in episodes),
              'reset_invariant_rows': len(read_csv(data / 'reset_checks.csv')),
              'reward_scale_identity_checked': True,
              'frozen_source_inputs_unchanged': True}
    repo = next(p for p in root.parents if (p / 'lab/pyproject.toml').is_file())
    for name, expected in run['source_sha256'].items():
        assert hashlib.sha256((repo / name).read_bytes()).hexdigest() == expected
    (data / 'validation.json').write_text(json.dumps(checks, indent=2) + '\n')
    import gymnasium
    package = Path(gymnasium.__file__).parent
    provenance = {'packages': {name: importlib.metadata.version(name) for name in ('gymnasium', 'Box2D', 'torch', 'numpy')},
                  'analysis_source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in (Path(__file__), root / 'check_policy_sensitivity.py')},
                  'gymnasium_physics_source_sha256': {name: hashlib.sha256((package / 'envs/box2d' / name).read_bytes()).hexdigest()
                                                      for name in ('car_racing.py', 'car_dynamics.py')}}
    (data / 'supplemental_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    manifest = {'complete': True, 'training': False, 'sha256': {
        str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in (data, root / 'figures') for p in sorted(folder.iterdir()) if p.is_file()}}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'validation': checks, 'reward_rescaling': summary, 'multi_start': summaries,
                      'R0_decomposition': decomposition}, indent=2))


if __name__ == '__main__':
    main()
