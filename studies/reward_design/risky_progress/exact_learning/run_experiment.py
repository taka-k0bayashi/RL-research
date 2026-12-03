"""Deterministic enumeration experiment; run from the repository root with uv."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_lab.algorithms.risky_progress_exact import CoupledPolicy, directions


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MODEL = ROOT / 'lab/src/rl_lab/algorithms/risky_progress_exact.py'
ENV = ROOT / 'lab/src/rl_lab/envs/risky_progress.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator else None


def run(config, updates):
    all_rows, summaries, curves = [], [], {}
    for policy in config['policies']:
        for method in config['methods']:
            theta = np.array([config['initial_a'], config['initial_b']], dtype=float)
            rows = []
            for step in range(updates + 1):
                stats = CoupledPolicy(*theta, policy['coupling'], policy['freeze_b']).statistics()
                updates_by_method, zero = directions(stats, config['penalty'])
                direction = updates_by_method[method]
                g, e, c = (stats[key] for key in (
                    'objective_gradient', 'exclusion_gradient', 'conditional_gradient'))
                row = dict(policy_type=policy['name'], method=method, coupling=policy['coupling'],
                           freeze_b=policy['freeze_b'], step=step, theta_a=float(theta[0]), theta_b=float(theta[1]))
                row.update({key: stats[key] for key in ('objective', 'skill', 'failure_rate', 'reference_failure')})
                row.update(objective_grad_norm=float(np.linalg.norm(g)),
                           exclusion_grad_norm=float(np.linalg.norm(e)),
                           conditional_grad_norm=float(np.linalg.norm(c)),
                           gradient_dot=float(g @ e), gradient_dot_corrected=float(g @ c),
                           gradient_cosine=cosine(g, e), gradient_cosine_corrected=cosine(g, c),
                           objective_gradient_zero=zero,
                           direction_a=float(direction[0]), direction_b=float(direction[1]),
                           direction_objective_dot=float(g @ direction),
                           de_direction_difference=float(np.linalg.norm(updates_by_method['D']-updates_by_method['E'])),
                           update_applied=step < updates,
                           update_norm=float(config['learning_rate'] * np.linalg.norm(direction)) if step < updates else 0.)
                rows.append(row)
                if step < updates:
                    theta += config['learning_rate'] * direction
            successful = np.array([r['objective'] >= config['success_objective'] and
                                   r['failure_rate'] <= config['success_failure'] for r in rows])
            hits = np.flatnonzero(successful)
            misses = np.flatnonzero(~successful)
            first = int(hits[0]) if hits.size else None
            sustained = (int(misses[-1]+1) if misses.size else 0) if successful[-1] else None
            final = rows[-1]
            summaries.append(dict(policy_type=policy['name'], method=method, coupling=policy['coupling'],
                freeze_b=policy['freeze_b'], updates=updates,
                final_objective=final['objective'], final_skill=final['skill'], final_failure_rate=final['failure_rate'],
                final_a=final['theta_a'], final_b=final['theta_b'],
                objective_min=min(r['objective'] for r in rows),
                failure_max=max(r['failure_rate'] for r in rows),
                first_success=first, maintained_success_from=sustained,
                maintained_after_first=bool(successful[first:].all()) if first is not None else False,
                final_success=bool(successful[-1]),
                objective_decreasing_updates=sum(rows[i+1]['objective'] < rows[i]['objective']-1e-12 for i in range(updates)),
                zero_objective_gradient_states=sum(r['objective_gradient_zero'] for r in rows)))
            all_rows.extend(rows)
            curves[(policy['name'], method)] = rows
    return all_rows, summaries, curves


def figures(config, curves, output):
    fig, axes = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
    for i, policy in enumerate(config['policies']):
        for j, key in enumerate(('objective', 'skill', 'failure_rate')):
            ax = axes[i, j]
            for method in config['methods']:
                rows = curves[(policy['name'], method)]
                ax.plot([r['step'] for r in rows], [r[key] for r in rows], label=method,
                        linestyle='--' if method == 'E' else '-', linewidth=1.4)
            if key != 'skill':
                ax.axhline(config['success_objective'] if key == 'objective' else config['success_failure'],
                           color='gray', linestyle=':', linewidth=1)
            ax.set_title(f"{policy['name']} / {key}")
            ax.set_ylim(-.02, 1.02 if key != 'failure_rate' else max(.32, ax.get_ylim()[1]))
            ax.grid(alpha=.25)
            if i == 3:
                ax.set_xlabel('SGD updates')
    axes[0, 0].legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'figures/learning_curves.png', dpi=160)
    plt.close(fig)


def verify(output, config, expected_updates):
    with gzip.open(output / 'data/learning.csv.gz', 'rt', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(p['name'], m) for p in config['policies'] for m in config['methods']}
    groups = {key: [] for key in expected}
    for row in rows:
        groups[(row['policy_type'], row['method'])].append(row)
        for key, value in row.items():
            if key not in ('policy_type', 'method', 'freeze_b', 'objective_gradient_zero', 'update_applied') and value:
                assert np.isfinite(float(value)), (key, value)
        assert abs(float(row['failure_rate']) - float(row['objective'])*(1-float(row['skill']))) < 1e-12
        if row['policy_type'] == 'P3':
            assert float(row['theta_b']) == 0.
        if row['method'] in ('A', 'D', 'E'):
            assert float(row['direction_objective_dot']) >= -1e-12
    for key, values in groups.items():
        assert [int(r['step']) for r in values] == list(range(expected_updates+1)), key
        assert sum(r['update_applied'] == 'True' for r in values) == expected_updates
        assert float(values[0]['theta_a']) == config['initial_a']
        assert float(values[0]['theta_b']) == config['initial_b']
        for before, after in zip(values, values[1:]):
            for coordinate in ('a', 'b'):
                assert abs(float(after['theta_'+coordinate]) - float(before['theta_'+coordinate])
                           - config['learning_rate']*float(before['direction_'+coordinate])) < 1e-12
    maximum_de = max(float(r['de_direction_difference']) for r in rows)
    maximum_de_trajectory = 0.
    for policy in config['policies']:
        d, e = groups[(policy['name'], 'D')], groups[(policy['name'], 'E')]
        maximum_de_trajectory = max(maximum_de_trajectory, max(
            abs(float(x[k])-float(y[k])) for x, y in zip(d, e)
            for k in ('theta_a', 'theta_b', 'objective', 'skill', 'failure_rate')))
    assert maximum_de < 1e-12
    assert maximum_de_trajectory < 1e-9
    summaries = list(csv.DictReader((output / 'data/summary.csv').open(encoding='utf-8', newline='')))
    assert len(summaries) == len(expected)
    for summary in summaries:
        values = groups[(summary['policy_type'], summary['method'])]
        good = [float(r['objective']) >= config['success_objective'] and
                float(r['failure_rate']) <= config['success_failure'] for r in values]
        hits = [i for i, success in enumerate(good) if success]
        misses = [i for i, success in enumerate(good) if not success]
        first = str(hits[0]) if hits else ''
        maintained = str(misses[-1]+1 if misses else 0) if good[-1] else ''
        assert summary['first_success'] == first and summary['maintained_success_from'] == maintained
        assert float(summary['objective_min']) == min(float(r['objective']) for r in values)
        assert float(summary['failure_max']) == max(float(r['failure_rate']) for r in values)
        for key in ('objective', 'skill', 'failure_rate'):
            assert float(summary['final_'+key]) == float(values[-1][key])
    return dict(complete=True, conditions=len(groups), updates_per_condition=expected_updates,
                total_updates=len(groups)*expected_updates, logged_states=len(rows),
                max_de_direction_difference=maximum_de, max_de_trajectory_difference=maximum_de_trajectory,
                all_finite=True, state_transitions_verified=True, summaries_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.toml')
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--pilot-updates', type=int)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding='utf-8'))
    updates = args.pilot_updates if args.pilot_updates is not None else config['updates']
    if updates < 1:
        raise ValueError('Positive updates required')
    if args.verify:
        result = verify(args.output, config, updates)
        manifest = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
        for name, expected in manifest['sha256'].items():
            assert digest(args.output / name) == expected, name
        print(json.dumps(result))
        return
    output = args.output.resolve()
    (output / 'data').mkdir(parents=True, exist_ok=True)
    (output / 'figures').mkdir(parents=True, exist_ok=True)
    if (output / 'data/learning.csv.gz').exists():
        raise FileExistsError('Preserve existing results; select a new output directory')
    started = time.perf_counter()
    rows, summaries, curves = run(config, updates)
    calculation_seconds = time.perf_counter()-started
    write_csv(output / 'data/learning.csv.gz', rows)
    write_csv(output / 'data/summary.csv', summaries)
    figures(config, curves, output)
    validation = verify(output, config, updates)
    elapsed = time.perf_counter()-started
    write_json(output / 'data/validation.json', validation)
    write_json(output / 'data/run.json', dict(device='CPU / NumPy', parallelism=1,
        optimizer='SGD ascent', exact_enumeration_outcomes=50, random_sampling=False,
        config=config, actual_updates=updates, calculation_seconds=calculation_seconds,
        elapsed_seconds=elapsed, python=sys.version, numpy=np.__version__, platform=platform.platform(),
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__).resolve(), args.config.resolve(), MODEL, ENV)}))
    write_json(output / 'manifest.json', dict(complete=True, sha256={
        str(p.relative_to(output)).replace('\\', '/'): digest(p)
        for folder in ('data', 'figures') for p in sorted((output / folder).rglob('*')) if p.is_file()}))
    print(json.dumps(dict(**validation, calculation_seconds=calculation_seconds, elapsed_seconds=elapsed)))


if __name__ == '__main__':
    main()
