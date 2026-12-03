"""Exact gradients and repeated finite-sample estimates, without training."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_lab.envs.risky_progress import IndependentPolicy, failure_probability, sampled_gradients


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--batches', type=int, default=4096)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20261203)
    args = parser.parse_args()
    if args.batches < 2 or args.episodes < 2:
        parser.error('Require at least two batches and two episodes per batch')
    started = time.perf_counter()
    root = args.output
    data, figures = root / 'data', root / 'figures'
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    repo = next(p for p in Path(__file__).resolve().parents if (p / 'lab/pyproject.toml').is_file())
    policy = IndependentPolicy()
    exact = policy.exact_gradients()
    g = exact['objective']
    exact_rows = []
    for name, gradient in exact.items():
        norm = np.linalg.norm(gradient)
        cosine = float(g @ gradient / (np.linalg.norm(g) * norm)) if norm > 1e-15 else None
        exact_rows.append({'signal': name, 'speed_gradient': gradient[0], 'skill_gradient': gradient[1],
                           'norm': norm, 'cosine_with_objective': cosine})
    write_csv(data / 'exact_gradients.csv', exact_rows)
    exact_updates = []
    for name in ('objective', 'total_raw', 'total_unconditional', 'total_conditional'):
        gradient = exact[name]
        # Fixed SGD learning rate; no Adam, entropy, normalization or clipping.
        step = .1 * gradient
        updated = IndependentPolicy(*step)
        before, after = policy.evaluate(), updated.evaluate()
        pv, pu = policy.probabilities
        qv, qu = updated.probabilities
        kl = float(pv @ np.log(pv / qv) + pu @ np.log(pu / qu))
        exact_updates.append({'signal': name, 'learning_rate': .1, 'step_norm': np.linalg.norm(step),
                              'kl_old_new': kl, **after,
                              **{key + '_change': after[key] - before[key] for key in before}})
    write_csv(data / 'one_step_exact.csv', exact_updates)

    v, u, f = policy.sample(np.random.default_rng(args.seed), args.batches, args.episodes)
    estimates, details = sampled_gradients(policy, v, u, f)
    offset_estimates, _ = sampled_gradients(policy, v, u, f, offset=2.)
    samples, stats, covariance = [], [], []
    for scenario, collection in (('risk_only', estimates), ('constant_offset_2', offset_estimates)):
        for method, gradients in collection.items():
            target = exact['total_raw' if method in ('R0', 'R1') else 'total_conditional']
            mean, std = gradients.mean(0), gradients.std(0, ddof=1)
            cov = np.cov(gradients, rowvar=False, ddof=1)
            row = {'scenario': scenario, 'method': method, 'batches': args.batches,
                   'episodes_per_batch': args.episodes,
                   'target': 'unconditional' if method in ('R0', 'R1') else 'conditional_reference',
                   'covariance_trace': np.trace(cov),
                   'rmse_to_reference': np.sqrt(np.mean(np.sum((gradients - target) ** 2, axis=1)))}
            for axis, label in enumerate(('speed', 'skill')):
                row.update({f'{label}_mean': mean[axis], f'{label}_std': std[axis],
                            f'{label}_mean_se': std[axis] / np.sqrt(args.batches),
                            f'{label}_reference': target[axis],
                            f'{label}_mean_minus_reference': mean[axis] - target[axis]})
            stats.append(row)
            covariance.append({'scenario': scenario, 'method': method, 'speed_speed': cov[0, 0],
                               'speed_skill': cov[0, 1], 'skill_skill': cov[1, 1]})
            for i, gradient in enumerate(gradients):
                samples.append({'scenario': scenario, 'method': method, 'batch': i,
                                'speed_gradient': gradient[0], 'skill_gradient': gradient[1]})
    write_csv(data / 'estimator_summary.csv', stats)
    write_csv(data / 'estimator_covariance.csv', covariance)
    write_csv(data / 'gradient_samples.csv', samples)
    # Same batches are reused: report paired differences, not independent SEs.
    paired = []
    for method in ('R1', 'R2', 'R3', 'oracle'):
        delta = estimates[method] - estimates['R0']
        paired.append({'method_minus_R0': method,
                       'speed_mean': delta[:, 0].mean(),
                       'speed_se': delta[:, 0].std(ddof=1) / np.sqrt(args.batches),
                       'skill_mean': delta[:, 1].mean(),
                       'skill_se': delta[:, 1].std(ddof=1) / np.sqrt(args.batches)})
    write_csv(data / 'paired_differences.csv', paired)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name in ('objective', 'total_raw', 'total_conditional'):
        gradient = exact[name]
        axes[0].quiver(0, 0, *gradient, angles='xy', scale_units='xy', scale=1,
                       label=name, color={'objective': 'black', 'total_raw': 'tab:red',
                                          'total_conditional': 'tab:blue'}[name])
    axes[0].set(xlim=(-.07, .15), ylim=(-.01, .09), xlabel='Speed tilt gradient',
                ylabel='Skill tilt gradient', title='Exact expectation (not training)')
    axes[0].axvline(0, color='gray', lw=.5)
    axes[0].legend(fontsize=8)
    methods = ('R0', 'R1', 'R2', 'R3', 'oracle')
    for shift, scenario in ((-.18, 'risk_only'), (.18, 'constant_offset_2')):
        values = [next(row['covariance_trace'] for row in stats
                       if row['scenario'] == scenario and row['method'] == method) for method in methods]
        axes[1].bar(np.arange(5) + shift, values, width=.36, label=scenario)
    axes[1].set(xticks=np.arange(5), xticklabels=methods, ylabel='Trace of batch-gradient covariance',
                title=f'{args.batches} independent batches, N={args.episodes}')
    axes[1].legend(fontsize=8)
    fig.savefig(figures / 'gradient_diagnostics.png', dpi=160)
    plt.close(fig)

    # Existing CarRacing logs are aggregate evidence, not per-trajectory scores.
    source = repo / 'studies/reward_design/car_racing/trajectory_comparison/combined/data/training_diagnostics.csv'
    with source.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    log_stats, seed_stats = [], []
    metrics = ('actor_grad_norm', 'advantage_mean', 'advantage_std', 'policy_kl')
    for selection in ('all_rows', 'eligible_update_rows'):
        selected = [row for row in rows if selection == 'all_rows' or float(row['eligible_episodes']) > 0]
        for method in ('R0', 'R1', 'R2', 'R3'):
            subset = [row for row in selected if row['method'] == method]
            log_stats.append({'selection': selection, 'method': method, 'rows': len(subset),
                              **{metric + '_median': float(np.median([float(row[metric]) for row in subset]))
                                 for metric in metrics}})
            for seed in range(5):
                seed_rows = [row for row in subset if int(row['seed']) == seed]
                seed_stats.append({'selection': selection, 'method': method, 'seed': seed, 'rows': len(seed_rows),
                                   **{metric + '_median': float(np.median([float(row[metric]) for row in seed_rows]))
                                      for metric in metrics}})
    write_csv(data / 'car_racing_log_summary.csv', log_stats)
    write_csv(data / 'car_racing_log_by_seed.csv', seed_stats)
    first = next(row for row in rows if row['method'] == 'R0' and row['seed'] == '0')
    run = {'experiment': 'Risky Progress exact gradient diagnostic', 'training': False,
           'device': 'CPU NumPy float64; no NN or optimizer training', 'seed': args.seed,
           'batches': args.batches, 'episodes_per_batch': args.episodes, 'penalty': 5., 'neighbors': 7,
           'speeds': policy.speeds.tolist(), 'skills': policy.skills.tolist(),
           'speed_probabilities': policy.probabilities[0].tolist(),
           'skill_probabilities': policy.probabilities[1].tolist(),
           'initial_metrics': policy.evaluate(),
           'deterministic_u0_speed_slope': 1 - 5 * float(failure_probability(1., 0.)),
           'deterministic_u1_speed_slope': 1 - 5 * float(failure_probability(1., 1.)),
           'finite_sample_details': details,
           'first_car_racing_R0_seed0': {key: first[key] for key in ('steps', *metrics)},
           'source_sha256': {str(path.relative_to(repo)).replace('\\', '/'): digest(path) for path in (
               Path(__file__).resolve(), repo / 'lab/src/rl_lab/envs/risky_progress.py', source)},
           'numpy_version': np.__version__, 'elapsed_seconds': time.perf_counter() - started,
           'limitations': ['No CarRacing rollouts or parameter updates were executed.',
               'R2/R3 references are population conditional gradients, not claims of finite-sample unbiasedness.',
               'R2 singleton signals are zero; KNN may compare different speeds.',
               'Conditional correction changes the expected gradient of the original reward.',
               'CarRacing log norms cannot establish gradient variance or causal learning failure.']}
    (data / 'run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {'study': run['experiment'], 'training': False,
                'sha256': {str(p.relative_to(root)).replace('\\', '/'): digest(p)
                           for folder in (data, figures) for p in sorted(folder.iterdir()) if p.is_file()}}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'elapsed_seconds': run['elapsed_seconds'], 'output': str(root),
                      'exact_gradients': {name: value.tolist() for name, value in exact.items()},
                      'car_racing_log_summary': log_stats}, indent=2))


if __name__ == '__main__':
    main()
