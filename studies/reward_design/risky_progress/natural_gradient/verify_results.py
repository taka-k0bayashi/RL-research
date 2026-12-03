"""Validate complete trajectories, actual KL, geometry invariance and P3 gaps."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from rl_lab.algorithms.risky_progress_natural import geometry, exact_kl


def verify(output, config, updates):
    output = Path(output)
    root = Path(__file__).resolve().parents[4]
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    for path, expected in manifest['sha256'].items():
        assert hashlib.sha256((output/path).read_bytes()).hexdigest() == expected, path
    run = json.loads((output/'data/run.json').read_text(encoding='utf-8'))
    assert run['actual_updates'] == updates and run['fisher_regularization'] is None
    assert run['device'] == 'CPU NumPy (non-NN)'
    for path, expected in run['input_sha256'].items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest() == expected, path
    with gzip.open(output/'data/learning.csv.gz', 'rt', newline='', encoding='utf-8') as file:
        groups = {}
        for row in csv.DictReader(file):
            groups.setdefault((row['protocol'],row['policy_type'],row['method']), []).append(row)
    expected_groups = {(r,p['name'],m) for r in config['protocols'] for p in config['policies'] for m in config['methods']}
    assert set(groups) == expected_groups
    with (output/'data/summary.csv').open(newline='', encoding='utf-8') as file:
        summaries = list(csv.DictReader(file))
    assert len(summaries) == len(expected_groups)
    optimum = json.loads((output/'data/p3_optimum.json').read_text())
    optimal_state = geometry(np.array([[optimum['theta_a'], -3*optimum['theta_a']]]))
    assert optimal_state['failure_rate'][0] <= config['success_failure']+1e-15
    assert abs(optimal_state['failure_rate'][0]-config['success_failure']) < 1e-14
    assert abs(optimal_state['objective'][0]-optimum['objective']) < 1e-14
    max_realized_error = 0.
    for summary in summaries:
        key = summary['protocol'], summary['policy_type'], summary['method']
        values = groups[key]
        assert [int(v['step']) for v in values] == list(range(updates+1)), key
        def column(name):
            return np.array([float(v[name]) for v in values])
        numeric = [k for k in values[0] if k not in ('protocol','policy_type','method','update_applied','stationary','kl_saturated','effective_update','objective_metric_zero')]
        for name in numeric:
            assert np.isfinite(column(name)).all(), (key, name)
        theta = np.stack((column('theta_a'), column('theta_b')), -1)
        phi = np.stack((column('x'), column('y')), -1)
        assert np.array_equal(theta[0], [config['initial_a'], config['initial_b']])
        k = config['policies'][int(summary['policy_type'][1:])]['coupling']
        np.testing.assert_allclose(phi[:, 0], theta[:, 0], atol=0.)
        np.testing.assert_allclose(phi[:, 1], theta[:, 1]-k*theta[:, 0], atol=1e-12)
        if summary['policy_type'] == 'P3':
            assert np.all(theta[:, 1] == 0.)
        direction = np.stack((column('direction_a'), column('direction_b')), -1)
        rates = column('learning_rate')
        np.testing.assert_allclose(theta[1:]-theta[:-1], rates[:-1,None]*direction[:-1], atol=2e-12, rtol=1e-8)
        assert sum(v['update_applied'] == 'True' for v in values) == updates
        assert sum(v['effective_update'] == 'True' for v in values) == int(summary['effective_updates'])
        assert sum(v['kl_saturated'] == 'True' for v in values) == int(summary['kl_saturated_iterations'])
        if summary['method'] in 'CFG':
            assert column('objective_direction_dot').min() >= -1e-14
            assert np.min(np.diff(column('objective'))) >= -1e-12
        state = geometry(phi)
        for logged, state_name in [('objective','objective'), ('skill','skill'), ('failure_rate','failure_rate')]:
            np.testing.assert_allclose(column(logged), state[state_name], atol=1e-13)
            assert float(summary['final_'+logged]) == column(logged)[-1]
        assert float(summary['objective_min']) == column('objective').min()
        assert float(summary['failure_max']) == column('failure_rate').max()
        good = (column('objective') >= config['success_objective']) & (column('failure_rate') <= config['success_failure'])
        hits, misses = np.flatnonzero(good), np.flatnonzero(~good)
        first = str(hits[0]) if len(hits) else ''
        maintained = str(misses[-1]+1 if len(misses) else 0) if good[-1] else ''
        assert summary['first_success'] == first and summary['maintained_success_from'] == maintained
        actual_state = {key:value[:-1] if isinstance(value,np.ndarray) else value for key,value in state.items()}
        observed_kl = exact_kl(actual_state, phi[1:]-phi[:-1])
        np.testing.assert_allclose(observed_kl, column('actual_kl')[:-1], rtol=1e-7, atol=1e-290)
        if summary['protocol'] == 'matched_kl':
            targets = column('shared_kl_target')[:-1]
            active = np.array([v['stationary'] == 'False' for v in values[:-1]])
            if active.any():
                error = float(np.max(abs(observed_kl[active]-targets[active])/targets[active]))
                max_realized_error = max(max_realized_error, error)
            assert np.max(abs(phi[1:]-phi[:-1])) <= config['canonical_increment_cap']+2e-12
        if summary['policy_type'] == 'P3':
            feasible = state['failure_rate'][-1] <= config['success_failure']+1e-14
            assert summary['p3_feasible'] == str(feasible)
            assert abs(float(summary['p3_constraint_violation'])-max(0.,state['failure_rate'][-1]-config['success_failure'])) < 1e-14
            if feasible:
                gap = optimum['objective']-state['objective'][-1]
                assert gap >= -1e-13 and abs(float(summary['p3_feasible_objective_gap'])-gap) < 1e-14
            else:
                assert summary['p3_feasible_objective_gap'] == ''
    assert max_realized_error < 1e-7
    with (output/'data/invariance.csv').open(newline='', encoding='utf-8') as file:
        invariance = list(csv.DictReader(file))
    for row in invariance:
        if row['method'] in 'DEFG':
            assert float(row['max_phi_difference']) < 1e-7, row
            assert float(row['max_probability_difference']) < 1e-10, row
            assert float(row['max_performance_difference']) < 1e-10, row
    return dict(complete=True, conditions=len(groups), updates_per_condition=updates,
        logged_states=sum(len(v) for v in groups.values()), total_updates=len(groups)*updates,
        maximum_realized_relative_kl_error=max_realized_error, natural_policy_invariance_verified=True,
        p3_optimum_and_feasibility_verified=True, all_state_transitions_verified=True)
