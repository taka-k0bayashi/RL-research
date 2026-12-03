"""Exact ordinary/natural gradients with fixed-rate and actual-KL controls."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rl_lab.algorithms.risky_progress_natural import (
    geometry, to_phi, update_directions, fisher_matrix, exact_kl, matched_steps)
from verify_results import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def csv_write(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def restricted_optimum(delta):
    low, high = -128., 128.
    for _ in range(80):
        middle = (low+high)/2
        state = geometry(np.array([[middle, -3*middle]]))
        if state['failure_rate'][0] <= delta:
            low = middle
        else:
            high = middle
    state = geometry(np.array([[low, -3*low]]))
    return dict(delta=delta, theta_a=low, theta_b=0., bracket=[low, high],
        objective=float(state['objective'][0]), skill=float(state['skill'][0]),
        failure_rate=float(state['failure_rate'][0]),
        argument='G strictly increases with a; C=G*Q strictly increases since Q increases with a for k=3. The unique C=delta root is globally optimal within P3.')


def run(protocol, config, updates, optimum):
    labels = [(p, m) for p in config['policies'] for m in config['methods']]
    coupling = np.array([p['coupling'] for p, _ in labels])
    frozen = np.array([p['freeze_b'] for p, _ in labels])
    methods = np.array([m for _, m in labels])
    theta = np.tile([config['initial_a'], config['initial_b']], (len(labels), 1))
    phi = to_phi(theta, coupling)
    first = np.full(len(labels), -1); last_bad = first.copy()
    minimum = np.ones(len(labels)); maximum = np.zeros(len(labels)); decreases = np.zeros(len(labels), dtype=int)
    previous = np.full(len(labels), .5); kl_sum = np.zeros(len(labels)); kl_max = np.zeros(len(labels))
    stationary_count = np.zeros(len(labels), dtype=int); zero_fisher_count = np.zeros(len(labels), dtype=int)
    raw_rank_loss = np.zeros(len(labels), dtype=int)
    effective_count = np.zeros(len(labels), dtype=int); saturated_count = np.zeros(len(labels), dtype=int)
    invariance = {m:dict(max_phi_difference=0., max_probability_difference=0., max_performance_difference=0.) for m in config['methods']}
    rows = []; maximum_kl_error = 0.
    for step in range(updates+1):
        state = geometry(phi)
        g, c = state['objective'], state['failure_rate']
        good = (g >= config['success_objective']) & (c <= config['success_failure'])
        first[(first < 0) & good] = step; last_bad[~good] = step
        minimum = np.minimum(minimum, g); maximum = np.maximum(maximum, c)
        decreases += g < previous-1e-12; previous = g.copy()
        dtheta, dphi, zero_objective_metric = update_directions(state, coupling, frozen, methods, config['penalty'])
        matrix = fisher_matrix(state, coupling, frozen)
        analytic_rank = (state['var_v'] > 0).astype(int)+(state['var_u'] > 0).astype(int)
        analytic_rank[frozen] = (matrix[frozen, 0, 0] > 0).astype(int)
        expected_rank = np.where(frozen, 1, 2)
        zero_fisher_count += analytic_rank < expected_rank
        raw_rank = np.linalg.matrix_rank(matrix)
        raw_rank_loss += raw_rank < expected_rank
        if protocol == 'matched_kl' and step < updates:
            rates, target, stationary = matched_steps(state, dphi, config['kl_ceiling'],
                config['canonical_increment_cap'], config['stationary_tolerance'], config['minimum_attainable_kl'], coupling, frozen)
        else:
            rates = np.full(len(labels), config['learning_rate']) if step < updates else np.zeros(len(labels))
            target = 0.; stationary = np.max(abs(dphi), axis=-1) <= config['stationary_tolerance']
        stationary_count += stationary if step < updates else 0
        next_phi = phi+rates[:, None]*dphi
        next_phi[frozen, 1] = -coupling[frozen]*next_phi[frozen, 0]
        applied_phi = next_phi-phi
        actual_kl = exact_kl(state, applied_phi)
        effective = np.any(applied_phi != 0., axis=-1) & (step < updates)
        saturated = stationary & (np.max(abs(dphi), axis=-1) > config['stationary_tolerance']) & (protocol == 'matched_kl') & (step < updates)
        effective_count += effective; saturated_count += saturated
        kl_sum += actual_kl; kl_max = np.maximum(kl_max, actual_kl)
        if protocol == 'matched_kl' and (~stationary).any() and step < updates:
            error = float(np.max(abs(actual_kl[~stationary]-target))/target) if target else 0.
            maximum_kl_error = max(maximum_kl_error, error)
        for method_index, method in enumerate(config['methods']):
            indices = [p*len(config['methods'])+method_index for p in range(3)]
            reference = indices[0]
            values = invariance[method]
            values['max_phi_difference'] = max(values['max_phi_difference'], float(np.max(abs(phi[indices]-phi[reference]))))
            values['max_probability_difference'] = max(values['max_probability_difference'],
                float(np.max(abs(state['pv'][indices]-state['pv'][reference]))),
                float(np.max(abs(state['pu'][indices]-state['pu'][reference]))))
            for key in ('objective', 'skill', 'failure_rate'):
                values['max_performance_difference'] = max(values['max_performance_difference'],
                    float(np.max(abs(state[key][indices]-state[key][reference]))))
        for i, (policy, method) in enumerate(labels):
            rows.append(dict(protocol=protocol, policy_type=policy['name'], method=method, step=step,
                theta_a=float(theta[i, 0]), theta_b=float(theta[i, 1]), x=float(phi[i, 0]), y=float(phi[i, 1]),
                objective=float(g[i]), skill=float(state['skill'][i]), failure_rate=float(c[i]),
                variance_v=float(state['var_v'][i]), variance_u=float(state['var_u'][i]),
                fisher_aa=float(matrix[i, 0, 0]), fisher_ab=float(matrix[i, 0, 1]), fisher_bb=float(matrix[i, 1, 1]),
                analytic_active_rank=int(analytic_rank[i]), raw_dense_rank=int(raw_rank[i]),
                objective_metric_zero=bool(zero_objective_metric[i]),
                direction_a=float(dtheta[i, 0]), direction_b=float(dtheta[i, 1]),
                learning_rate=float(rates[i]), update_applied=step < updates,
                actual_kl=float(actual_kl[i]), shared_kl_target=target,
                stationary=bool(stationary[i]),
                kl_saturated=bool(saturated[i]), effective_update=bool(effective[i]),
                objective_direction_dot=float(state['gg_phi'][i]@dphi[i]),
                delta_x=float(applied_phi[i, 0]), delta_y=float(applied_phi[i, 1])))
        if step < updates:
            phi = next_phi
            theta = np.stack((phi[:, 0], phi[:, 1]+coupling*phi[:, 0]), -1)
            theta[frozen, 1] = 0.
            assert np.isfinite(theta).all()
    summaries = []
    for i, (policy, method) in enumerate(labels):
        is_p3 = policy['freeze_b']
        feasible = c[i] <= config['success_failure']+1e-14
        summaries.append(dict(protocol=protocol, policy_type=policy['name'], method=method, updates=updates,
            final_a=float(theta[i, 0]), final_b=float(theta[i, 1]), final_x=float(phi[i, 0]), final_y=float(phi[i, 1]),
            final_objective=float(g[i]), final_skill=float(state['skill'][i]), final_failure_rate=float(c[i]),
            objective_min=float(minimum[i]), failure_max=float(maximum[i]),
            first_success=int(first[i]) if first[i] >= 0 else None,
            maintained_success_from=int(last_bad[i]+1) if good[i] else None,
            final_success=bool(good[i]), objective_decreasing_updates=int(decreases[i]),
            kl_sum=float(kl_sum[i]), kl_max=float(kl_max[i]), stationary_updates=int(stationary_count[i]),
            effective_updates=int(effective_count[i]), kl_saturated_iterations=int(saturated_count[i]),
            analytic_rank_loss_states=int(zero_fisher_count[i]), raw_dense_rank_loss_states=int(raw_rank_loss[i]),
            p3_feasible=bool(feasible) if is_p3 else None,
            p3_constraint_violation=float(max(0., c[i]-config['success_failure'])) if is_p3 else None,
            p3_optimal_objective=optimum['objective'] if is_p3 else None,
            p3_feasible_objective_gap=float(optimum['objective']-g[i]) if is_p3 and feasible else None,
            p3_a_distance=float(abs(theta[i, 0]-optimum['theta_a'])) if is_p3 else None))
    invariant_rows = [dict(protocol=protocol, method=m, **value) for m, value in invariance.items()]
    return rows, summaries, invariant_rows, maximum_kl_error


def plot(rows, output):
    for protocol in ('fixed_rate', 'matched_kl'):
        fig, axes = plt.subplots(4, 3, figsize=(14, 12), sharex=True)
        for p in range(4):
            for j, key in enumerate(('objective', 'skill', 'failure_rate')):
                for method in 'ABCDEFG':
                    chosen = [r for r in rows if r['protocol'] == protocol and r['policy_type'] == f'P{p}' and r['method'] == method]
                    axes[p, j].plot([r['step'] for r in chosen], [r[key] for r in chosen], label=method,
                        linestyle='--' if method in 'FG' else '-', linewidth=1.2)
                axes[p, j].set_title(f'P{p} / {key}'); axes[p, j].grid(alpha=.2)
                axes[p, j].set_ylim(-.02, 1.02)
                if key != 'skill':
                    axes[p, j].axhline(.95 if key == 'objective' else .05, color='gray', linestyle=':', linewidth=.8)
        axes[0, 0].legend(ncol=7, fontsize=7)
        fig.tight_layout(); fig.savefig(output/f'figures/{protocol}.png', dpi=140); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--config', type=Path, default=HERE/'config.toml')
    parser.add_argument('--updates', type=int)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding='utf-8'))
    updates = args.updates if args.updates is not None else config['updates']
    if args.verify:
        print(json.dumps(verify(args.output, config, updates))); return
    out = args.output
    if (out/'data/summary.csv').exists():
        raise FileExistsError('Use a fresh output to preserve prior results')
    for sub in ('data', 'figures'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    optimum = restricted_optimum(config['success_failure'])
    rows, summaries, invariances, errors = [], [], [], {}
    for protocol in config['protocols']:
        curve, summary, invariant, error = run(protocol, config, updates, optimum)
        rows.extend(curve); summaries.extend(summary); invariances.extend(invariant); errors[protocol] = error
    calculation_seconds = time.perf_counter()-started
    csv_write(out/'data/learning.csv.gz', rows); csv_write(out/'data/summary.csv', summaries)
    csv_write(out/'data/invariance.csv', invariances)
    json_write(out/'data/p3_optimum.json', optimum)
    plot(rows, out)
    sources = [Path(__file__).resolve(), HERE/'verify_results.py', args.config.resolve(),
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_natural.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py', ROOT/'lab/src/rl_lab/envs/risky_progress.py']
    json_write(out/'data/run.json', dict(device='CPU NumPy (non-NN)', parallelism=1, actual_updates=updates,
        calculation_seconds=calculation_seconds, elapsed_seconds=time.perf_counter()-started,
        numpy=np.__version__, platform=platform.platform(), config=config,
        maximum_relative_kl_matching_error=errors, fisher_regularization=None,
        kl_protocol='Shared attainable realized KL=min(ceiling,minimum KL at canonical cap); stationary and attainable-KL<1e-12 policies inactive and logged',
        input_sha256={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    json_write(out/'manifest.json', dict(complete=True, sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('data','figures') for p in (out/folder).rglob('*') if p.is_file()}))
    result = verify(out, config, updates)
    print(json.dumps({**result, 'elapsed_seconds':time.perf_counter()-started}))


if __name__ == '__main__':
    main()
