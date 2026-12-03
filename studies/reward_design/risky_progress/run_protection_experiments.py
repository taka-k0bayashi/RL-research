"""Two exact-expectation studies: distribution protection and safe updates."""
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

from rl_lab.algorithms import risky_progress_distribution as dist
from rl_lab.algorithms.risky_progress_constrained import cpo_update, safeguard
from rl_lab.algorithms.risky_progress_learning import moments, project
from rl_lab.algorithms.risky_progress_natural import geometry, exact_kl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOLDERS = dict(distribution='distribution_protection', safety='safety_comparison')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def distribution_run(config, updates):
    labels = [(family, k, method) for family in config['velocity_families']
              for k in config['powers'] for method in config['methods']]
    categorical = np.array([family == 'categorical' for family, _, _ in labels])
    powers = np.array([k for _, k, _ in labels]); methods = np.array([m for _, _, m in labels])
    count = len(labels)
    theta = np.zeros((count, 6))
    theta[:, :5] = config['initial_velocity_logits']; theta[:, 5] = config['initial_control_tilt']
    states = np.zeros((updates+1, count, 6))
    extras = np.zeros((updates+1, count, 5))
    for step in range(updates+1):
        states[step] = theta
        if step == updates:
            break
        state = dist.statistics(theta, powers)
        full, exclusion = dist.directions(state, categorical, methods, config['penalty'])
        next_theta, rates = dist.bounded_update(theta, state, full, config['nominal_learning_rate'],
                                               config['kl_ceiling'], config['canonical_increment_cap'])
        # Component-only counterfactual uses the accepted full step's rate,
        # at the very same policy, without changing the training trajectory.
        extra_delta = theta+rates[:, None]*config['penalty']*exclusion-theta
        extras[step, :, 0] = rates
        extras[step, :, 1] = dist.kl(state, next_theta-theta)
        extras[step, :, 2] = dist.categorical_kl(state['pv'], extra_delta[:, :5])
        extras[step, :, 3] = dist.metric(state, np.c_[np.tile(dist.V, (count, 1)), np.zeros(count)], exclusion)
        extras[step, :, 4] = dist.metric(state, exclusion, exclusion)
        theta = next_theta
    return labels, states, extras


def feasible_optima(delta):
    low, high = -128., 128.
    for _ in range(90):
        a = (low+high)/2
        if geometry(np.array([[a, -3*a]]))['failure_rate'][0] <= delta:
            low = a
        else:
            high = a
    s = geometry(np.array([[low, -3*low]]))
    return {'P0': dict(objective=1., failure_rate=.02, attained=False,
                       explanation='Supremum v=1,u=1 on closure; finite exponential tilts approach it.'),
            'P3': dict(objective=float(s['objective'][0]), failure_rate=float(s['failure_rate'][0]),
                       theta_a=low, bracket=[low, high], attained=True,
                       explanation='G and C strictly increase with a on y=-3a; unique C=delta root is optimal.')}


def historical_direction(phi, frozen, penalty, method, initial_reference):
    coupling = np.where(frozen, 3., 0.)
    theta = np.column_stack((phi[:, 0], phi[:, 1]+coupling*phi[:, 0]))
    theta[frozen, 1] = 0.
    state = moments(theta, coupling, frozen)
    weight = np.clip(1-np.maximum(0., state['reference_failure']-.05)/(initial_reference-.05), 0., 1.)
    weight[method == 'S0'] = 1.
    protected = project(state['gg'], state['gc'])
    gradient = state['gg']+penalty[:, None]*((1-weight[:, None])*protected+weight[:, None]*state['ge'])
    dphi = np.column_stack((gradient[:, 0], gradient[:, 1]-coupling*gradient[:, 0]))
    return dphi, state, weight


def safety_run(config, updates):
    labels = [(policy, method) for policy in config['policies'] for method in config['methods']]
    frozen = np.array([p == 'P3' for p, _ in labels]); methods = np.array([m for _, m in labels])
    count = len(labels); phi = np.zeros((count, 2)); penalty = np.full(count, config['initial_lambda'])
    states = np.zeros((updates+1, count, 2)); extras = np.zeros((updates+1, count, 7))
    reference0 = geometry(np.zeros((1, 2)))['failure_rate'][0]/.5
    for step in range(updates+1):
        states[step] = phi
        direction, stats, weight = historical_direction(phi, frozen, penalty, methods, reference0)
        extras[step, :, 0] = penalty; extras[step, :, 1] = weight
        if step == updates:
            break
        next_phi = phi+config['learning_rate']*direction
        next_phi[frozen, 1] = -3*next_phi[frozen, 0]
        for i, (_, method) in enumerate(labels):
            if method in ('S1', 'S3'):
                if method == 'S1':
                    next_phi[i], info = cpo_update(phi[i], bool(frozen[i]), config['delta'], config['kl_ceiling'])
                else:
                    next_phi[i], info = safeguard(phi[i], next_phi[i], bool(frozen[i]), config['delta'], config['kl_ceiling'])
                extras[step, i, 3:6] = [info['recovery'], info['accepted'], info['halvings']]
            else:
                extras[step, i, 4] = 1.
        extras[step, :, 2] = exact_kl(geometry(phi), next_phi-phi)
        extras[step, :, 6] = np.linalg.norm(next_phi-phi, axis=-1)
        # S1 has no dual parameter. Others retain the historical dual rule.
        dual = methods != 'S1'
        penalty[dual] = np.maximum(0., penalty[dual]+config['dual_learning_rate']*(stats['failure_rate'][dual]-config['delta']))
        phi = next_phi
    return labels, states, extras


def evaluate(study, labels, states):
    flat = states.reshape(-1, states.shape[-1])
    if study == 'distribution':
        powers = np.tile([label[1] for label in labels], len(states))
        s = dist.statistics(flat, powers)
        keys = ['objective', 'skill', 'failure_rate', 'variance', 'moment', 'reference']
        result = {key:s[key].reshape(states.shape[:2]) for key in keys}
        result['p_stop'] = s['pv'][:, 0].reshape(states.shape[:2])
        result['p_max'] = s['pv'][:, -1].reshape(states.shape[:2])
        result['probabilities'] = s['pv'].reshape((*states.shape[:2], 5))
    else:
        s = geometry(flat)
        result = {key:s[key].reshape(states.shape[:2]) for key in ['objective', 'skill', 'failure_rate']}
    return result


def summarize(config, labels, states, extras, values):
    updates = len(states)-1; summaries = []
    optima = feasible_optima(config.get('delta', .05))
    for i, label in enumerate(labels):
        g = values['objective'][:, i]; c = values['failure_rate'][:, i]
        if config['study'] == 'distribution':
            row = dict(velocity_family=label[0], power=label[1], method=label[2])
            good = (g >= config['success_objective']) & (c <= config['success_failure'])
        else:
            row = dict(policy_type=label[0], method=label[1])
            optimum = optima[label[0]]['objective']
            violation = np.maximum(c-config['delta'], 0.)
            good = (c <= config['delta']+config['feasibility_tolerance']) & (g >= optimum-config['success_objective_tolerance'])
            row.update(feasible_optimum=optimum, objective_gap=optimum-g[-1], constraint_violation=violation[-1],
                       cumulative_violation=float(violation[:-1].sum()),
                       recovery_updates=int(extras[:-1, i, 3].sum()),
                       rejected_updates=int((extras[:-1, i, 4] == 0).sum()), final_lambda=extras[-1, i, 0])
        success = np.flatnonzero(good); bad = np.flatnonzero(~good)
        row.update(updates=updates, final_objective=g[-1], final_skill=values['skill'][-1, i], final_failure_rate=c[-1],
                   objective_min=g.min(), failure_max=c.max(), first_success=int(success[0]) if len(success) else None,
                   maintained_success_from=int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None),
                   effective_updates=int(np.any(np.diff(states[:, i], axis=0) != 0., axis=-1).sum()),
                   kl_total=float(extras[:-1, i, 1 if config['study'] == 'distribution' else 2].sum()))
        if config['study'] == 'distribution':
            row.update(final_variance=values['variance'][-1, i], final_p_stop=values['p_stop'][-1, i],
                       final_p_max=values['p_max'][-1, i], exclusion_velocity_kl_total=extras[:-1, i, 2].sum(),
                       maximum_exclusion_velocity_kl=extras[:-1, i, 2].max())
        summaries.append(row)
    return summaries


def export(config, labels, states, extras, output, elapsed):
    values = evaluate(config['study'], labels, states)
    summaries = summarize(config, labels, states, extras, values)
    np.savez_compressed(output/'data/states.npz', states=states, extras=extras)
    write_csv(output/'data/summary.csv', summaries)
    rows = []
    distribution = config['study'] == 'distribution'
    for t in range(len(states)):
        for i, label in enumerate(labels):
            row = dict(step=t, method=label[-1])
            if distribution:
                row.update(velocity_family=label[0], power=label[1], control_tilt=states[t, i, 5],
                    learning_rate=extras[t, i, 0], actual_kl=extras[t, i, 1], exclusion_velocity_kl=extras[t, i, 2],
                    goal_exclusion_inner=extras[t, i, 3], exclusion_fisher_norm_squared=extras[t, i, 4])
                for j in range(5):
                    row[f'velocity_logit_{j}'] = states[t, i, j]
                    row[f'p_v{j}'] = values['probabilities'][t, i, j]
            else:
                row.update(policy_type=label[0], theta_a=states[t, i, 0],
                    theta_b=0. if label[0] == 'P3' else states[t, i, 1], control_tilt=states[t, i, 1],
                    lambda_value=extras[t, i, 0], transition_weight=extras[t, i, 1], actual_kl=extras[t, i, 2],
                    recovery=extras[t, i, 3], accepted=extras[t, i, 4], backtracks=extras[t, i, 5])
            row.update({k:v[t, i] for k, v in values.items() if k != 'probabilities'})
            rows.append(row)
    write_csv(output/'data/learning.csv.gz', rows)
    columns = ['objective', 'failure_rate', 'variance', 'p_stop', 'p_max'] if distribution else ['objective', 'failure_rate']
    groups = [(family, k) for family in config['velocity_families'] for k in config['powers']] if distribution else [(p,) for p in config['policies']]
    fig, axes = plt.subplots(len(groups), len(columns), figsize=(4*len(columns), 2.7*len(groups)), squeeze=False)
    for row, group in enumerate(groups):
        for col, key in enumerate(columns):
            for i, label in enumerate(labels):
                if label[:-1] == group:
                    axes[row, col].plot(values[key][:, i], label=label[-1])
            axes[row, col].set_title('/'.join(map(str, group))+' / '+key); axes[row, col].grid(alpha=.2)
            if key == 'failure_rate':
                axes[row, col].axhline(.05, color='grey', linestyle=':')
    axes[0, 0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(output/'figures/learning.png', dpi=140); plt.close(fig)
    if distribution:
        # Same fixed initial policy, removing learning-path confounding.
        initial = states[0]; powers = np.array([l[1] for l in labels]); s = dist.statistics(initial, powers)
        category = np.array([l[0] == 'categorical' for l in labels]); methods = np.array([l[-1] for l in labels])
        _, ex = dist.directions(s, category, methods, config['penalty'])
        tangent_rows = []
        for i, label in enumerate(labels):
            centered = ex[i, :5]-s['pv'][i]@ex[i, :5]
            tangent_rows.append(dict(velocity_family=label[0], power=label[1], method=label[-1],
                objective_derivative=dist.metric({k:v[i:i+1] for k, v in s.items()},
                    np.r_[dist.V, 0.][None], ex[i:i+1])[0],
                exclusion_control_direction=ex[i, 5], **{f'centered_logit_{j}':centered[j] for j in range(5)}))
        write_csv(output/'data/initial_directions.csv', tangent_rows)
        fisher, ix, ip, _, conditional, residual = dist.score_fisher_decomposition(np.zeros(6), 2)
        write_json(output/'data/score_decomposition.json', dict(fisher=fisher.tolist(), ix=ix.tolist(), ip=ip.tolist(),
            maximum_fisher_residual=float(abs(fisher-ix-ip).max()), conditional_score_residual=float(abs(conditional-residual).max()),
            nullspace_dimension_independent=1, nullspace_dimension_restricted_p3=0))
    else:
        write_json(output/'data/feasible_optima.json', feasible_optima(config['delta']))
        historic = []
        with (HERE/'adaptive_constraint/data/summary.csv').open() as file:
            prior = list(csv.DictReader(file))
        for row in summaries:
            if row['method'] in ['S0', 'S2']:
                old = next(r for r in prior if r['policy_type'] == row['policy_type'] and r['method'] == {'S0':'L1','S2':'L3'}[row['method']])
                historic.append(dict(policy_type=row['policy_type'], method=row['method'],
                    objective_difference=row['final_objective']-float(old['final_objective']),
                    failure_difference=row['final_failure_rate']-float(old['final_failure_rate'])))
        write_csv(output/'data/historical_controls.csv', historic)
    sources = [Path(__file__).resolve(), HERE/FOLDERS[config['study']]/'config.toml',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_distribution.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_constrained.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_natural.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py']
    write_json(output/'data/run.json', dict(config=config, device='CPU NumPy (non-NN)', parallelism=1,
        numpy=np.__version__, platform=platform.platform(), calculation_seconds=elapsed,
        input_sha256={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    write_json(output/'manifest.json', dict(complete=True, sha256={str(p.relative_to(output)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data', 'figures'] for p in (output/folder).rglob('*') if p.is_file()}))


def verify(output):
    run = json.loads((output/'data/run.json').read_text()); config = run['config']
    study = config['study']; updates = config['updates']
    for name, digest in run['input_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    manifest = json.loads((output/'manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == digest, name
    labels = ([(f, k, m) for f in config['velocity_families'] for k in config['powers'] for m in config['methods']]
              if study == 'distribution' else [(p, m) for p in config['policies'] for m in config['methods']])
    data = np.load(output/'data/states.npz'); states, extras = data['states'], data['extras']
    assert states.shape == (updates+1, len(labels), 6 if study == 'distribution' else 2)
    assert np.isfinite(states).all() and np.isfinite(extras).all()
    values = evaluate(study, labels, states)
    assert ((values['failure_rate'] >= 0) & (values['failure_rate'] <= 1)).all()
    if study == 'distribution':
        assert (states[:, :, 0] == 0.).all()
        # Stream chunks so verification does not need a second full training.
        for start in range(0, updates, 100):
            end = min(updates, start+100); count = end-start
            old = states[start:end].reshape(-1, 6); next_theta = states[start+1:end+1].reshape(-1, 6)
            powers = np.tile([l[1] for l in labels], count)
            category = np.tile([l[0] == 'categorical' for l in labels], count)
            methods = np.tile([l[-1] for l in labels], count)
            s = dist.statistics(old, powers); full, ex = dist.directions(s, category, methods, config['penalty'])
            x = extras[start:end].reshape(-1, 5); delta = next_theta-old
            np.testing.assert_array_equal(old+x[:, :1]*full, next_theta)
            np.testing.assert_allclose(dist.kl(s, delta), x[:, 1], atol=1e-14)
            assert (x[:, 1] <= config['kl_ceiling']*(1+1e-9)).all()
            assert (x[:, 0] <= config['nominal_learning_rate']).all() and (x[:, 0] >= 0).all()
            np.testing.assert_allclose(dist.categorical_kl(s['pv'], (old+x[:, :1]*config['penalty']*ex-old)[:, :5]), x[:, 2], atol=1e-14)
            keep = np.isin(methods, ['N0', 'N2', 'N4', 'N5'])
            assert (x[keep, 2] == 0.).all()
        for i, label in enumerate(labels):
            if label[0] == 'one_parameter':
                np.testing.assert_allclose(states[:, i, :5], states[:, i, 4:5]*dist.V, atol=1e-10)
        for family in config['velocity_families']:
            for power in config['powers']:
                indices = [labels.index((family, power, m)) for m in ['N2', 'N4', 'N5']]
                np.testing.assert_allclose(states[:, indices[0]], states[:, indices[1]], atol=1e-12)
                np.testing.assert_array_equal(states[:, indices[0]], states[:, indices[2]])
    else:
        for start in range(0, updates, 100):
            end = min(updates, start+100); count = end-start
            old = states[start:end].reshape(-1, 2); new = states[start+1:end+1].reshape(-1, 2)
            x = extras[start:end].reshape(-1, 7); next_x = extras[start+1:end+1].reshape(-1, 7)
            frozen = np.tile([l[0] == 'P3' for l in labels], count)
            methods = np.tile([l[-1] for l in labels], count)
            s = geometry(old); sn = geometry(new)
            np.testing.assert_allclose(exact_kl(s, new-old), x[:, 2], atol=1e-14)
            protected = np.isin(methods, ['S1', 'S3']); prior_feasible = s['failure_rate'] <= config['delta']+1e-12
            assert (x[protected, 2] <= config['kl_ceiling']*(1+1e-9)).all()
            assert (sn['failure_rate'][protected & prior_feasible] <= config['delta']+1.01e-12).all()
            assert (sn['failure_rate'][protected & ~prior_feasible] <= s['failure_rate'][protected & ~prior_feasible]+1e-14).all()
            np.testing.assert_array_equal(new[frozen, 1], -3*new[frozen, 0])
            direction, historical, weight = historical_direction(old, frozen, x[:, 0], methods, .2748)
            chosen = np.isin(methods, ['S0', 'S2'])
            expected = old+config['learning_rate']*direction
            expected[frozen, 1] = -3*expected[frozen, 0]
            np.testing.assert_allclose(new[chosen], expected[chosen], atol=1e-12)
            dual = methods != 'S1'
            np.testing.assert_allclose(next_x[dual, 0], np.maximum(0., x[dual, 0]+config['dual_learning_rate']*(historical['failure_rate'][dual]-config['delta'])), atol=1e-12)
        if updates == 5000:
            with (output/'data/historical_controls.csv').open() as file:
                for row in csv.DictReader(file):
                    assert abs(float(row['objective_difference'])) < 1e-12
                    assert abs(float(row['failure_difference'])) < 1e-12
    calculated = summarize(config, labels, states, extras, values)
    with (output/'data/summary.csv').open() as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == len(calculated)
    for actual, expected in zip(saved, calculated):
        for key, value in expected.items():
            if isinstance(value, (float, np.floating)):
                assert abs(float(actual[key])-value) < 1e-10, key
            else:
                assert actual[key] == ('' if value is None else str(value)), key
    # CSV is the human-readable view of the archived complete state sequence.
    with gzip.open(output/'data/learning.csv.gz', 'rt') as file:
        csv_rows = 0
        for row in csv.DictReader(file):
            t, i = divmod(csv_rows, len(labels))
            assert int(row['step']) == t and row['method'] == labels[i][-1]
            for key in ['objective', 'skill', 'failure_rate']:
                assert float(row[key]) == values[key][t, i]
            csv_rows += 1
    assert csv_rows == (updates+1)*len(labels)
    return dict(complete=True, study=study, conditions=len(labels), budget_iterations=updates*len(labels),
                states_verified=csv_rows, effective_updates=sum(r['effective_updates'] for r in calculated),
                all_transitions_verified=True, input_and_artifact_hashes_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=FOLDERS, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args(); output = args.output or HERE/FOLDERS[args.study]
    if args.verify:
        print(json.dumps(verify(output))); return
    config = tomllib.loads((HERE/FOLDERS[args.study]/'config.toml').read_text())
    if args.updates is not None:
        config['updates'] = args.updates
    assert config['updates'] > 0
    if (output/'data').exists():
        raise FileExistsError('Select fresh output; existing results are never overwritten')
    (output/'data').mkdir(parents=True); (output/'figures').mkdir()
    start = time.perf_counter()
    labels, states, extras = (distribution_run if args.study == 'distribution' else safety_run)(config, config['updates'])
    elapsed = time.perf_counter()-start
    export(config, labels, states, extras, output, elapsed)
    result = verify(output)
    write_json(output/'verification.json', result)
    print(json.dumps({**result, 'calculation_seconds':elapsed, 'total_seconds':time.perf_counter()-start}))


if __name__ == '__main__':
    main()
