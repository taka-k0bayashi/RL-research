"""Finite iid batches represented exactly by multinomial sufficient statistics."""
import argparse
import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_lab.algorithms.risky_progress_learning import (
    moments, outcome_distribution, count_gradients, select_direction)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def experiment(updates, seeds, batch, stride, checkpoint):
    descriptors = [(p, m, s) for p in range(4) for m in 'ABCDE' for s in range(seeds)]
    ptype = np.array([d[0] for d in descriptors])
    methods = np.array([d[1] for d in descriptors])
    seed_labels = np.array([d[2] for d in descriptors])
    coupling = np.array([0., 1., 3., 3.])[ptype]
    frozen = ptype == 3
    theta = np.zeros((len(descriptors), 2))
    generators = [np.random.default_rng(seed) for seed in range(seeds)]
    first, last_bad = np.full(len(theta), -1), np.full(len(theta), -1)
    gmin, cmax = np.ones(len(theta)), np.zeros(len(theta))
    decreases = np.zeros(len(theta), dtype=int)
    previous = np.full(len(theta), .5)
    rows = []
    singleton_total = np.zeros(len(theta))
    squared_error = np.zeros(len(theta))
    for step in range(updates+1):
        stats = moments(theta, coupling, frozen)
        g, c = stats['objective'], stats['failure_rate']
        gmin = np.minimum(gmin, g); cmax = np.maximum(cmax, c)
        good = (g >= .95) & (c <= .05)
        first[(first < 0) & good] = step
        last_bad[~good] = step
        decreases += g < previous-1e-12
        previous = g.copy()
        empirical, direction = None, np.zeros_like(theta)
        if step < updates:
            probability = outcome_distribution(stats)
            counts = np.zeros_like(probability, dtype=np.int64)
            for seed, rng in enumerate(generators):
                mask = seed_labels == seed
                counts[mask] = rng.multinomial(batch, probability[mask])
            empirical = count_gradients(counts, stats, coupling, frozen)
            direction = select_direction(empirical, methods, 5.)
            truth = select_direction(stats, methods, 5.)
            squared_error += ((direction-truth)**2).sum(-1)
            singleton_total += empirical['singleton_fraction']
        if step % stride == 0 or step == updates:
            for i, (p, method, seed) in enumerate(descriptors):
                rows.append(dict(policy_type=f'P{p}', method=method, seed=seed, batch_size=batch, step=step,
                    theta_a=float(theta[i, 0]), theta_b=float(theta[i, 1]), objective=float(g[i]),
                    skill=float(stats['skill'][i]), failure_rate=float(c[i]),
                    singleton_fraction=float(empirical['singleton_fraction'][i]) if empirical is not None else None,
                    update_norm=float(.1*np.linalg.norm(direction[i])), update_applied=step < updates))
        if step < updates:
            theta += .1*direction
            assert np.isfinite(theta).all()
        completed_updates = step+1 if step < updates else step
        if (step < updates and completed_updates % 1000 == 0) or step == updates:
            checkpoint.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(checkpoint / f'batch{batch}_step{completed_updates}.npz', theta=theta,
                completed_updates=completed_updates, metrics_through_step=step,
                first_success=first, last_failure=last_bad, objective_min=gmin, failure_max=cmax)
            save_json(checkpoint / f'batch{batch}_rng{completed_updates}.json', [rng.bit_generator.state for rng in generators])
    summaries = []
    for i, (p, method, seed) in enumerate(descriptors):
        summaries.append(dict(policy_type=f'P{p}', method=method, seed=seed, batch_size=batch, updates=updates,
            final_a=float(theta[i, 0]), final_b=float(theta[i, 1]), final_objective=float(g[i]),
            final_skill=float(stats['skill'][i]), final_failure_rate=float(c[i]),
            objective_min=float(gmin[i]), failure_max=float(cmax[i]),
            first_success=int(first[i]) if first[i] >= 0 else None,
            maintained_success_from=int(last_bad[i]+1) if good[i] else None,
            maintained_after_first=bool(first[i] >= 0 and last_bad[i] < first[i]), final_success=bool(good[i]),
            objective_decreasing_updates=int(decreases[i]),
            mean_singleton_fraction=float(singleton_total[i]/updates),
            direction_rmse_vs_true=float(np.sqrt(squared_error[i]/updates))))
    return rows, summaries


def plot(rows, batches, seeds, output):
    fig, axes = plt.subplots(4, len(batches), figsize=(5*len(batches), 12), squeeze=False)
    exact_path = HERE.parent / 'exact_learning/data/learning.csv.gz'
    with gzip.open(exact_path, 'rt', encoding='utf-8') as file:
        exact = list(csv.DictReader(file))
    for p in range(4):
        for j, batch in enumerate(batches):
            ax = axes[p, j]
            for method in 'ABCDE':
                selected = [r for r in rows if r['policy_type'] == f'P{p}' and r['method'] == method and r['batch_size'] == batch]
                steps = sorted({r['step'] for r in selected})
                values = np.array([[r['objective'] for r in selected if r['seed'] == seed] for seed in range(seeds)])
                line, = ax.plot(steps, np.median(values, axis=0), label=method)
                ax.fill_between(steps, *np.quantile(values, [.1, .9], axis=0), color=line.get_color(), alpha=.1)
                ref = [r for r in exact if r['policy_type'] == f'P{p}' and r['method'] == method and int(r['step']) <= max(steps)]
                ax.plot([int(r['step']) for r in ref], [float(r['objective']) for r in ref],
                        color=line.get_color(), linestyle=':', alpha=.7, linewidth=.9)
            ax.set_title(f'P{p} / N={batch}'); ax.set_ylim(0, 1.02); ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=5)
    fig.tight_layout(); fig.savefig(output / 'figures/objective.png', dpi=140); plt.close(fig)


def verify(output, updates, seeds, batches):
    with (output / 'data/summary.csv').open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    expected = {(f'P{p}', m, s, b) for p in range(4) for m in 'ABCDE' for s in range(seeds) for b in batches}
    actual = {(r['policy_type'], r['method'], int(r['seed']), int(r['batch_size'])) for r in rows}
    assert len(rows) == len(expected) and actual == expected
    for r in rows:
        assert int(r['updates']) == updates
        assert np.isfinite([float(r[k]) for k in ('final_a', 'final_b', 'final_objective', 'final_skill', 'final_failure_rate')]).all()
        assert abs(float(r['final_failure_rate'])-float(r['final_objective'])*(1-float(r['final_skill']))) < 1e-12
        if r['policy_type'] == 'P3':
            assert float(r['final_b']) == 0.
    with gzip.open(output / 'data/learning.csv.gz', 'rt', encoding='utf-8') as file:
        curves = list(csv.DictReader(file))
    groups = {}
    for r in curves:
        key = r['policy_type'], r['method'], int(r['seed']), int(r['batch_size'])
        groups.setdefault(key, []).append(r)
    assert groups.keys() == expected
    for r in rows:
        key = r['policy_type'], r['method'], int(r['seed']), int(r['batch_size'])
        values = groups[key]
        assert int(values[0]['step']) == 0 and int(values[-1]['step']) == updates
        assert len({int(v['step']) for v in values}) == len(values)
        assert float(values[-1]['theta_a']) == float(r['final_a'])
        assert float(values[-1]['theta_b']) == float(r['final_b'])
        assert float(values[-1]['objective']) == float(r['final_objective'])
    for batch in batches:
        keys = [(f'P{p}', m, s, batch) for p in range(4) for m in 'ABCDE' for s in range(seeds)]
        for checkpoint in sorted((output / 'checkpoints').glob(f'batch{batch}_step*.npz')):
            saved = np.load(checkpoint)
            step = int(saved['completed_updates'])
            assert step <= updates
            # Logging stride must include checkpoint boundaries in standard runs.
            if any(int(r['step']) == step for r in groups[keys[0]]):
                logged = np.array([[float(r['theta_a']), float(r['theta_b'])]
                    for key in keys for r in groups[key] if int(r['step']) == step])
                np.testing.assert_array_equal(saved['theta'], logged)
            assert (output / 'checkpoints' / f'batch{batch}_rng{step}.json').is_file()
    return dict(complete=True, conditions=len(rows), updates_per_condition=updates,
        total_updates=len(rows)*updates, seeds=seeds, batches=batches,
        sampled_episodes=sum(20*seeds*updates*b for b in batches), curve_rows=len(curves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--updates', type=int, default=5000)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--batches', type=int, nargs='+', default=[32, 128, 512])
    parser.add_argument('--stride', type=int, default=50)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        result = verify(args.output, args.updates, args.seeds, args.batches)
        manifest = json.loads((args.output / 'manifest.json').read_text())
        for name, expected in manifest['sha256'].items():
            assert hashlib.sha256((args.output / name).read_bytes()).hexdigest() == expected
        print(json.dumps(result)); return
    if min(args.updates, args.seeds, args.stride, *args.batches) < 1 or min(args.batches) < 2:
        raise ValueError('Invalid counts')
    out = args.output
    if (out / 'data/summary.csv').exists():
        raise FileExistsError('Use a fresh output to preserve prior evidence')
    for sub in ('data', 'figures', 'checkpoints'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows, summaries = [], []
    for batch in args.batches:
        curve, summary = experiment(args.updates, args.seeds, batch, args.stride, out / 'checkpoints')
        rows.extend(curve); summaries.extend(summary)
        save_json(out / 'status.json', dict(completed_batches=batch, elapsed_seconds=time.perf_counter()-started))
    write_csv(out / 'data/learning.csv.gz', rows); write_csv(out / 'data/summary.csv', summaries)
    plot(rows, args.batches, args.seeds, out)
    result = verify(out, args.updates, args.seeds, args.batches)
    save_json(out / 'data/validation.json', result)
    sources = [Path(__file__).resolve(), ROOT / 'lab/src/rl_lab/algorithms/risky_progress_learning.py', ROOT / 'lab/src/rl_lab/envs/risky_progress.py']
    save_json(out / 'data/run.json', dict(**result, device='CPU NumPy (non-NN)', parallelism=1,
        elapsed_seconds=time.perf_counter()-started, learning_rate=.1, penalty=5., stride=args.stride,
        sampling='Independent iid batches via exact multinomial counts, separate RNG seeds; no standardization',
        input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    save_json(out / 'manifest.json', dict(complete=True, sha256={str(p.relative_to(out)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data', 'figures') for p in (out / folder).rglob('*') if p.is_file()}))
    print(json.dumps({**result, 'elapsed_seconds': time.perf_counter()-started}))


if __name__ == '__main__':
    main()
