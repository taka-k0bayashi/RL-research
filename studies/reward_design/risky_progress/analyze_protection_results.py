"""Derived analysis and additional transition checks; never retrains policies."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_lab.algorithms import risky_progress_distribution as dist
from rl_lab.algorithms.risky_progress_constrained import cpo_update, safeguard
from run_protection_experiments import (
    HERE, evaluate, historical_direction, verify, write_csv, write_json)


def load(folder):
    out = HERE/folder
    verify(out)
    config = json.loads((out/'data/run.json').read_text())['config']
    data = np.load(out/'data/states.npz')
    labels = ([(f, k, m) for f in config['velocity_families'] for k in config['powers'] for m in config['methods']]
              if config['study'] == 'distribution' else [(p, m) for p in config['policies'] for m in config['methods']])
    return out, config, data['states'], data['extras'], labels


def manifest_add(out, analysis):
    analysis['analysis_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(out/'data/analysis.json', analysis)
    manifest = json.loads((out/'manifest.json').read_text())
    # Existing measured artifacts must still have their original fingerprints.
    for name, digest in manifest['sha256'].items():
        if name not in ['data/analysis.json', 'data/component_updates.csv', 'data/method_comparison.csv',
                        'data/curve_snapshots.csv', 'data/safety_evaluation.csv', 'figures/components.png', 'figures/violations.png']:
            assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
    manifest['sha256'] = {str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data', 'figures'] for p in (out/folder).rglob('*') if p.is_file()}
    write_json(out/'manifest.json', manifest)


def distribution_analysis():
    out, config, states, extras, labels = load('distribution_protection')
    values = evaluate('distribution', labels, states)
    powers = np.array([l[1] for l in labels]); categorical = np.array([l[0] == 'categorical' for l in labels])
    methods = np.array([l[-1] for l in labels])
    comparisons = []
    for family in config['velocity_families']:
        for power in config['powers']:
            conditional, projected = [labels.index((family, power, m)) for m in ['N2', 'N3']]
            difference = abs(values['probabilities'][:, conditional]-values['probabilities'][:, projected]).max()
            if family == 'one_parameter' or power == 1:
                assert difference < 1e-12
            else:
                assert difference > .001
            comparisons.append(dict(velocity_family=family, power=power,
                maximum_probability_difference=float(difference),
                maximum_objective_difference=float(abs(values['objective'][:, conditional]-values['objective'][:, projected]).max()),
                maximum_variance_difference=float(abs(values['variance'][:, conditional]-values['variance'][:, projected]).max())))
    write_csv(out/'data/method_comparison.csv', comparisons)
    components, snapshots = [], []
    for step in [0, 100, 300, 700, 1500, 5000]:
        s = dist.statistics(states[step], powers)
        for i, label in enumerate(labels):
            snapshots.append(dict(step=step, velocity_family=label[0], power=label[1], method=label[-1],
                **{k:values[k][step, i] for k in ['objective', 'skill', 'failure_rate', 'variance', 'p_stop', 'p_max']}))
        if step == 5000:
            continue
        goal, exclusion = dist.directions(s, categorical, methods, config['penalty'])
        delta = extras[step, :, :1]*config['penalty']*exclusion
        after = dist.statistics(states[step]+delta, powers)
        for i, label in enumerate(labels):
            dv = delta[i, :5]-(s['pv'][i]@delta[i, :5])
            components.append(dict(step=step, velocity_family=label[0], power=label[1], method=label[-1],
                objective_linear_change=float(s['pv'][i]@((dist.V-s['objective'][i])*dv)),
                objective_actual_change=float(after['objective'][i]-s['objective'][i]),
                variance_actual_change=float(after['variance'][i]-s['variance'][i]),
                failure_actual_change=float(after['failure_rate'][i]-s['failure_rate'][i]),
                velocity_kl=float(dist.categorical_kl(s['pv'][i:i+1], delta[i:i+1, :5])[0])))
    write_csv(out/'data/component_updates.csv', components); write_csv(out/'data/curve_snapshots.csv', snapshots)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for j, power in enumerate(config['powers']):
        for method in ['N1', 'N2', 'N3', 'N5']:
            i = labels.index(('categorical', power, method))
            axes[j].plot(extras[:, i, 2], label=method)
        axes[j].set_title(f'categorical / k={power} / exclusion-only velocity KL')
        axes[j].set_yscale('symlog', linthresh=1e-14); axes[j].grid(alpha=.2)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out/'figures/components.png', dpi=140); plt.close(fig)
    with (out/'data/summary.csv').open() as file:
        summary = list(csv.DictReader(file))
    analysis = dict(conditions=len(labels), budget_iterations=5000*len(labels), states=len(states)*len(labels),
        effective_updates=sum(int(r['effective_updates']) for r in summary),
        maximum_actual_kl=float(extras[:, :, 1].max()),
        maximum_conditional_exclusion_velocity_kl=float(extras[:, np.isin(methods, ['N2','N4','N5']), 2].max()),
        all_comparison_claims_verified=True,
        limits=['Independent product policy only; N2=N4=N5 here.',
                'N3 protects the local expectation; a finite step need not preserve it exactly.',
                'KL is a common ceiling, not equal realized or cumulative KL.',
                'Full update changes velocity through objective; protection concerns exclusion only.',
                'Reported endpoint G=1 can be floating point rounding, not finite-parameter determinism.'])
    manifest_add(out, analysis)
    return analysis


def safety_analysis():
    out, config, states, extras, labels = load('safety_comparison')
    frozen = np.array([l[0] == 'P3' for l in labels]); methods = np.array([l[-1] for l in labels])
    rechecked = 0
    # Exact replay of all S1/S3 proposals, rejection decisions and backtracks.
    # This is verification of saved transitions, not another training run.
    for step in range(5000):
        direction, _, _ = historical_direction(states[step], frozen, extras[step, :, 0], methods, .2748)
        proposed = states[step]+config['learning_rate']*direction
        proposed[frozen, 1] = -3*proposed[frozen, 0]
        for i, label in enumerate(labels):
            if label[-1] not in ['S1', 'S3']:
                continue
            if label[-1] == 'S1':
                expected, info = cpo_update(states[step, i], bool(frozen[i]), config['delta'], config['kl_ceiling'])
            else:
                expected, info = safeguard(states[step, i], proposed[i], bool(frozen[i]), config['delta'], config['kl_ceiling'])
            np.testing.assert_allclose(expected, states[step+1, i], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(extras[step, i, 3:6], [info['recovery'], info['accepted'], info['halvings']])
            rechecked += 1
    assert rechecked == 20000
    values = evaluate('safety', labels, states)
    with (out/'data/summary.csv').open() as file:
        summary = list(csv.DictReader(file))
    # Separate reporting tolerance from line search's 1e-12 cost safeguard.
    # Raw violations remain untouched, including tiny positive roundoff values.
    tolerance = 1e-10; evaluation = []
    for i, (policy, method) in enumerate(labels):
        optimum = float(summary[i]['feasible_optimum'])
        feasible = values['failure_rate'][:, i] <= config['delta']+tolerance
        near = values['objective'][:, i] >= optimum-config['success_objective_tolerance']
        good = feasible & near; bad = np.flatnonzero(~good)
        first = np.flatnonzero(good)
        feasible_times = np.flatnonzero(feasible)
        evaluation.append(dict(policy_type=policy, method=method, feasibility_tolerance=tolerance,
            final_feasible=bool(feasible[-1]), first_feasible=int(feasible_times[0]) if len(feasible_times) else None,
            first_near_optimum=int(first[0]) if len(first) else None,
            maintained_near_optimum=int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None),
            objective_gap=optimum-values['objective'][-1, i],
            raw_final_violation=max(0., values['failure_rate'][-1, i]-config['delta'])))
    write_csv(out/'data/safety_evaluation.csv', evaluation)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, policy in enumerate(config['policies']):
        for i, label in enumerate(labels):
            if label[0] == policy:
                violation = np.maximum(0., values['failure_rate'][:-1, i]-config['delta'])
                axes[row, 0].plot(np.cumsum(violation), label=label[-1])
                axes[row, 1].plot(values['objective'][:, i], values['failure_rate'][:, i], label=label[-1])
        axes[row, 0].set_title(policy+' / cumulative violation')
        axes[row, 1].set_title(policy+' / objective vs failure'); axes[row, 1].axhline(.05, color='grey', linestyle=':')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    axes[0, 0].legend(); fig.tight_layout(); fig.savefig(out/'figures/violations.png', dpi=140); plt.close(fig)
    analysis = dict(conditions=len(labels), budget_iterations=40000, states=len(states)*len(labels),
        effective_updates=sum(int(r['effective_updates']) for r in summary),
        cpo_and_recovery_transitions_replayed=rechecked, safety_evaluation_tolerance=tolerance,
        maximum_actual_kl_safeguarded=float(extras[:, np.isin(methods, ['S1', 'S3']), 2].max()),
        historical_controls_verified=4,
        limits=['S0/S2 historical Euclidean SGD; S1 Fisher trust region; S3 hybrid: not an optimizer-matched ablation.',
                'All policies initially violate delta: no claim of zero violations throughout learning.',
                'CPO-type exact bandit subproblem; no general MDP or implementation-wide CPO guarantee.',
                'S3 can stall at constraint boundary: recovery alone is insufficient.',
                'Cumulative violation sums over optimizer iterates, not sampled physical failures.'])
    manifest_add(out, analysis)
    return analysis


if __name__ == '__main__':
    print(json.dumps(dict(distribution=distribution_analysis(), safety=safety_analysis())))
