"""Capability-dependent constraints and auxiliary controls, exact expectations."""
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

from rl_lab.algorithms.risky_progress_learning import U, moments, project, auxiliary_gradient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv_write(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main(default_study='constraint', default_output=HERE):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--study', choices=['constraint', 'auxiliary'], default=default_study)
    parser.add_argument('--updates', type=int, default=5000)
    parser.add_argument('--stride', type=int, default=25)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    methods = ['L1', 'L2', 'L3'] if args.study == 'constraint' else ['fixed', 'linear', 'conditional', 'automatic']
    if args.verify:
        result = verify(args.output, args.updates, methods)
        print(json.dumps(result)); return
    if min(args.updates, args.stride) < 1:
        raise ValueError('Positive update count and stride required')
    output = args.output
    if (output / 'data/summary.csv').exists():
        raise FileExistsError('Select a fresh output directory')
    for sub in ('data', 'figures'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    config = dict(study=args.study, updates=args.updates, learning_rate=.1, dual_learning_rate=.05,
        initial_lambda=5., delta=.05, initial_alpha=2., meta_learning_rate=10., stride=args.stride,
        transition='current capability Q=E[q(u)], initial Q=.2748; denominator Q0-delta',
        meta_objective='one-step future objective G, no safety term or outer normalization',
        linear_schedule='alpha=2*(1-step/updates); terminal zero', alpha_projection=[0., 2.])
    labels = [(p, m) for p in range(4) for m in methods]
    ptype = np.array([p for p, _ in labels]); method_array = np.array([m for _, m in labels])
    coupling = np.array([0., 1., 3., 3.])[ptype]; frozen = ptype == 3
    theta = np.zeros((len(labels), 2)); penalty = np.full(len(labels), 5.); alpha = np.full(len(labels), 2.)
    first = np.full(len(labels), -1); last_bad = first.copy()
    gmin = np.ones(len(labels)); cmax = np.zeros(len(labels)); rows = []
    started = time.perf_counter()
    for step in range(args.updates+1):
        stats = moments(theta, coupling, frozen)
        g, c, q = (stats[k] for k in ('objective', 'failure_rate', 'reference_failure'))
        w = np.clip(1-np.maximum(0., q-.05)/(.2748-.05), 0., 1.)
        protected = project(stats['gg'], stats['gc'])
        if args.study == 'constraint':
            protected[method_array == 'L2'] = stats['gc'][method_array == 'L2']
            w[method_array == 'L1'] = 1.
        gradient = stats['gg']+penalty[:, None]*((1-w[:, None])*protected+w[:, None]*stats['ge'])
        h = 1-g*(stats['pu'] @ ((U-.5)**2/4))
        meta_gradient = np.zeros(len(labels))
        if args.study == 'auxiliary':
            alpha[method_array == 'linear'] = 2*(1-step/args.updates)
            gh = auxiliary_gradient(stats, coupling, frozen)
            conditional = method_array == 'conditional'
            gh[conditional] = auxiliary_gradient(stats, coupling, frozen, conditional=True)[conditional]
            gradient += alpha[:, None]*gh
            # Differentiating G(theta + lr*(base+alpha*gh(theta))) with respect
            # to alpha is exactly lr * gradG(theta_next) dot gh(theta).
            future = moments(theta+.1*gradient, coupling, frozen)
            meta_gradient = .1*(future['gg']*gh).sum(-1)
        good = (g >= .95) & (c <= .05)
        first[(first < 0) & good] = step; last_bad[~good] = step
        gmin = np.minimum(gmin, g); cmax = np.maximum(cmax, c)
        if step % args.stride == 0 or step == args.updates:
            for i, (p, method) in enumerate(labels):
                rows.append(dict(policy_type=f'P{p}', method=method, step=step,
                    theta_a=float(theta[i, 0]), theta_b=float(theta[i, 1]), objective=float(g[i]),
                    skill=float(stats['skill'][i]), failure_rate=float(c[i]), reference_failure=float(q[i]),
                    lambda_value=float(penalty[i]), transition_weight=float(w[i]), auxiliary=float(h[i]),
                    alpha_value=float(alpha[i]) if args.study == 'auxiliary' else 0.,
                    alpha_meta_gradient=float(meta_gradient[i]),
                    update_a=float(.1*gradient[i, 0]) if step < args.updates else 0.,
                    update_b=float(.1*gradient[i, 1]) if step < args.updates else 0.))
        if step < args.updates:
            theta += .1*gradient
            penalty = np.maximum(0., penalty+.05*(c-.05))
            if args.study == 'auxiliary':
                auto = method_array == 'automatic'
                alpha[auto] = np.clip(alpha[auto]+10*meta_gradient[auto], 0., 2.)
            assert np.isfinite(theta).all() and np.isfinite(penalty).all()
    summaries = [dict(policy_type=f'P{p}', method=m, updates=args.updates,
        final_objective=float(g[i]), final_skill=float(stats['skill'][i]), final_failure_rate=float(c[i]),
        objective_min=float(gmin[i]), failure_max=float(cmax[i]), final_alpha=float(alpha[i]) if args.study == 'auxiliary' else 0.,
        final_lambda=float(penalty[i]), final_transition=float(w[i]),
        first_success=int(first[i]) if first[i] >= 0 else None,
        maintained_success_from=int(last_bad[i]+1) if good[i] else None,
        final_success=bool(good[i]), final_a=float(theta[i, 0]), final_b=float(theta[i, 1]))
        for i, (p, m) in enumerate(labels)]
    csv_write(output / 'data/learning.csv.gz', rows); csv_write(output / 'data/summary.csv', summaries)
    fig, axes = plt.subplots(4, 4, figsize=(15, 12), sharex=True)
    for p in range(4):
        for j, key in enumerate(['objective', 'failure_rate', 'lambda_value',
                                 'alpha_value' if args.study == 'auxiliary' else 'transition_weight']):
            for method in methods:
                chosen = [r for r in rows if r['policy_type'] == f'P{p}' and r['method'] == method]
                axes[p, j].plot([r['step'] for r in chosen], [r[key] for r in chosen], label=method)
            axes[p, j].set_title(f'P{p} / {key}'); axes[p, j].grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / 'figures/learning.png', dpi=140); plt.close(fig)
    np.savez_compressed(output / 'data/final_state.npz', theta=theta, penalty=penalty, alpha=alpha)
    json_write(output / 'data/run.json', dict(device='CPU NumPy (non-NN)', parallelism=1, config=config,
        elapsed_seconds=time.perf_counter()-started,
        input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__).resolve(), ROOT / 'lab/src/rl_lab/algorithms/risky_progress_learning.py']}))
    json_write(output / 'manifest.json', dict(complete=True, sha256={str(p.relative_to(output)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data', 'figures') for p in (output / folder).rglob('*') if p.is_file()}))
    result = verify(output, args.updates, methods)
    print(json.dumps({**result, 'elapsed_seconds':time.perf_counter()-started}))


def verify(output, updates, methods):
    manifest = json.loads((output / 'manifest.json').read_text())
    for path, expected in manifest['sha256'].items():
        assert hashlib.sha256((output / path).read_bytes()).hexdigest() == expected
    with (output / 'data/summary.csv').open(newline='') as file:
        summary = list(csv.DictReader(file))
    expected = {(f'P{p}', m) for p in range(4) for m in methods}
    assert {(r['policy_type'], r['method']) for r in summary} == expected and len(summary) == len(expected)
    with gzip.open(output / 'data/learning.csv.gz', 'rt', newline='') as file:
        curves = list(csv.DictReader(file))
    for r in summary:
        assert int(r['updates']) == updates
        chosen = [x for x in curves if (x['policy_type'], x['method']) == (r['policy_type'], r['method'])]
        assert int(chosen[0]['step']) == 0 and int(chosen[-1]['step']) == updates
        for x in chosen:
            assert np.isfinite([float(x[k]) for k in ('theta_a', 'theta_b', 'objective', 'skill', 'lambda_value')]).all()
            assert float(x['lambda_value']) >= 0 and 0 <= float(x['transition_weight']) <= 1
            assert 0 <= float(x['alpha_value']) <= 2
            assert abs(float(x['failure_rate'])-float(x['objective'])*(1-float(x['skill']))) < 1e-12
        for key in ('objective', 'skill', 'failure_rate'):
            assert float(r['final_'+key]) == float(chosen[-1][key])
    state = np.load(output / 'data/final_state.npz')
    assert np.isfinite(state['theta']).all() and (state['penalty'] >= 0).all()
    return dict(complete=True, conditions=len(summary), updates_per_condition=updates)


if __name__ == '__main__':
    main()
