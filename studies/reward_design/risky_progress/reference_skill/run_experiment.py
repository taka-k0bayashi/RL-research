"""Exact Risky Progress v3: execution safety versus reference skill."""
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

from rl_lab.algorithms.risky_progress_skill import (
    V, U, FAILURE, MU, initial_parameters, statistics, exact_kl, update)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
METRICS = ['actual_kl', 'skill_execution_kl', 'skill_reference_kl', 'cpo_local_kl',
           'skill_accepted', 'skill_rate', 'cpo_accepted', 'recovery', 'backtracks', 'update_scale', 'cost_restorations']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def evaluate(states):
    from rl_lab.algorithms.risky_progress_learning import normalize
    p = normalize(states)
    pv = p[:, :, 0]; pu = p[:, :, 1:]
    conditional = (pu*FAILURE).sum(-1)
    safe = (conditional <= .05) & (V > 0)
    return dict(objective=pv@V, failure_rate=(pv*conditional).sum(-1), skill_cost=conditional@MU,
        conditional=conditional, pv=pv, pu=pu, stationary_probability=pv[:, :, 0],
        safe_max_speed=np.max(np.where(safe, V, 0.), axis=-1))


def summarize(config, states, events):
    s = evaluate(states); summaries = []
    for i, method in enumerate(config['methods']):
        feasible = s['failure_rate'][:, i] <= config['delta']+config['evaluation_tolerance']
        joint = feasible & (s['objective'][:, i] >= config['success_objective']) & (s['skill_cost'][:, i] <= config['success_skill_cost'])
        performance = feasible & (s['objective'][:, i] >= config['success_objective'])
        def timing(good):
            first, bad = np.flatnonzero(good), np.flatnonzero(~good)
            return (int(first[0]) if len(first) else None,
                    int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None))
        first, maintained = timing(joint); perf_first, perf_maintained = timing(performance)
        summaries.append(dict(method=method, updates=len(states)-1, final_objective=s['objective'][-1, i],
            final_failure_rate=s['failure_rate'][-1, i], final_skill_cost=s['skill_cost'][-1, i],
            final_safe_max_speed=s['safe_max_speed'][-1, i], final_stationary_probability=s['stationary_probability'][-1, i],
            objective_min=s['objective'][:, i].min(), failure_max=s['failure_rate'][:, i].max(),
            cumulative_violation=np.maximum(0., s['failure_rate'][:-1, i]-config['delta']).sum(),
            first_joint_success=first, maintained_joint_success=maintained,
            first_performance_success=perf_first, maintained_performance_success=perf_maintained,
            actual_kl_total=events[:, i, 0].sum(), maximum_actual_kl=events[:, i, 0].max(),
            effective_updates=int(np.any(np.diff(states[:, i], axis=0) != 0., axis=(1, 2)).sum()),
            skill_updates=int(np.count_nonzero(events[:, i, 4])), recovery_updates=int(np.count_nonzero(events[:, i, 7]))))
    return s, summaries


def finite_sample_decision(config, summaries):
    v3, v4 = [next(r for r in summaries if r['method'] == method) for method in ['V3','V4']]
    earlier = (v4['maintained_joint_success'] is not None and
               (v3['maintained_joint_success'] is None or v4['maintained_joint_success'] < v3['maintained_joint_success']))
    no_more_violation = v4['cumulative_violation'] <= v3['cumulative_violation']+config['evaluation_tolerance']
    return dict(triggered=bool(earlier and no_more_violation), earlier_joint_success=bool(earlier),
                no_more_cumulative_violation=bool(no_more_violation),
                criterion=config['finite_sample_trigger'],
                limitation='Oracle gradient directions already cover rare speeds. Any sampled follow-up must charge extra skill data and cost/KL evaluation data.')


def run(config, updates):
    n = len(config['methods'])
    theta = np.tile(initial_parameters(), (n, 1, 1))
    # Explicitly use the declared initial probabilities, not inherited values.
    theta[:, 0] = np.log(np.array(config['initial_velocity'])/config['initial_velocity'][0])
    theta[:, 1:] = np.log(np.array(config['initial_control'])/config['initial_control'][0])
    np.testing.assert_array_equal(config['reference_distribution'], MU)
    states = np.zeros((updates+1, n, 6, 5)); skill_states = np.zeros((updates, n, 6, 5))
    events = np.zeros((updates, n, len(METRICS)))
    for step in range(updates+1):
        states[step] = theta
        if step == updates:
            break
        for i, method in enumerate(config['methods']):
            theta[i], skill_states[step, i], metrics = update(theta[i], method, config['delta'], config['kl_ceiling'],
                config['penalty'], config['nominal_rate'], config['skill_budget_fraction'])
            events[step, i] = [metrics[key] for key in METRICS]
    return states, skill_states, events


def export(output, config, states, skill_states, events, elapsed):
    s, summary = summarize(config, states, events)
    np.savez_compressed(output/'data/states.npz', states=states, skill_states=skill_states, events=events)
    write_csv(output/'data/summary.csv', summary)
    rows, speeds = [], []
    for t in range(len(states)):
        for i, method in enumerate(config['methods']):
            row = dict(step=t, method=method,
                **{key:s[key][t, i] for key in ['objective','failure_rate','skill_cost','stationary_probability','safe_max_speed']})
            row.update({key:events[t, i, j] if t < len(events) else 0. for j, key in enumerate(METRICS)})
            for j in range(5):
                row[f'conditional_failure_v{j}'] = s['conditional'][t, i, j]
                row[f'probability_v{j}'] = s['pv'][t, i, j]
                optimum = int(np.argmin(FAILURE[j]))
                speeds.append(dict(step=t, method=method, speed=V[j], velocity_probability=s['pv'][t, i, j],
                    reference_probability=MU[j], conditional_failure=s['conditional'][t, i, j],
                    mean_control=s['pu'][t, i, j]@U,
                    optimal_control_probability=s['pu'][t, i, j, optimum] if j > 0 else 0.))
            rows.append(row)
    write_csv(output/'data/learning.csv.gz', rows); write_csv(output/'data/conditional_skill.csv.gz', speeds)
    write_json(output/'data/finite_sample_decision.json', finite_sample_decision(config, summary))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for j, key in enumerate(['objective','failure_rate','skill_cost','safe_max_speed','stationary_probability']):
        ax = axes.flat[j]
        for i, method in enumerate(config['methods']):
            ax.plot(s[key][:, i], label=method)
        if key in ['failure_rate','skill_cost']:
            ax.axhline(.05, color='grey', linestyle=':')
        ax.set_title(key); ax.grid(alpha=.2)
    for i, method in enumerate(config['methods']):
        axes.flat[5].plot(np.cumsum(np.maximum(0., s['failure_rate'][:-1, i]-.05)), label=method)
    axes.flat[5].set_title('cumulative actual constraint violation'); axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(output/'figures/learning.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    for i, method in enumerate(config['methods']):
        im = axes[i].imshow(s['conditional'][:, i, 1:].T, origin='lower', aspect='auto', vmin=0, vmax=.3,
            extent=(0, len(states)-1, .125, 1.125), cmap='magma_r')
        axes[i].set_yticks(V[1:]); axes[i].set_ylabel(method+' / speed')
    axes[-1].set_xlabel('iteration'); fig.colorbar(im, ax=list(axes), label='P(failure | speed)', fraction=.025)
    fig.savefig(output/'figures/conditional_skill.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    sources = [Path(__file__).resolve(), HERE/'config.toml', ROOT/'lab/src/rl_lab/algorithms/risky_progress_skill.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_distribution.py', ROOT/'lab/src/rl_lab/algorithms/risky_progress_natural.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py', ROOT/'lab/src/rl_lab/envs/risky_progress.py']
    write_json(output/'data/run.json', dict(config=config, device='CPU NumPy (non-NN)', parallelism=1,
        calculation_seconds=elapsed, numpy=np.__version__, platform=platform.platform(),
        exact_oracle=True, expected_cost_evaluations_not_sampled_experience=True,
        fisher_regularization=None, metric_names=METRICS,
        input_sha256={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    write_json(output/'manifest.json', dict(complete=True, sha256={str(p.relative_to(output)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data','figures'] for p in (output/folder).rglob('*') if p.is_file()}))


def verify(output, replay=True):
    run_info = json.loads((output/'data/run.json').read_text()); config = run_info['config']
    for name, digest in run_info['input_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    manifest = json.loads((output/'manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == digest, name
    data = np.load(output/'data/states.npz'); states, skills, events = data['states'], data['skill_states'], data['events']
    n = len(config['methods']); updates = config['updates']
    assert states.shape == (updates+1, n, 6, 5) and skills.shape == (updates, n, 6, 5)
    assert events.shape == (updates, n, len(METRICS))
    assert np.isfinite(states).all() and np.isfinite(skills).all() and np.isfinite(events).all()
    assert (states[..., 0] == 0.).all()
    s, summary = summarize(config, states, events)
    assert (events[:, :, 0] <= config['kl_ceiling']*(1+1e-9)).all()
    for i, method in enumerate(config['methods']):
        if method in ['V3', 'V4']:
            assert (s['failure_rate'][:, i] <= config['delta']+1.01e-12).all()
        if method == 'V4':
            sk = evaluate(skills[:, i:i+1])
            np.testing.assert_array_equal(skills[:, i, 0], states[:-1, i, 0])
            assert (sk['failure_rate'][:, 0] <= config['delta']+1.01e-12).all()
            assert (sk['skill_cost'][:, 0] <= s['skill_cost'][:-1, i]+1e-14).all()
            assert (events[:, i, 2] <= config['kl_ceiling']*config['skill_budget_fraction']*(1+1e-9)).all()
        for t in range(updates):
            assert abs(exact_kl(statistics(states[t, i]), states[t+1, i]-states[t, i])-events[t, i, 0]) < 1e-13
            if replay:
                final, skill, info = update(states[t, i], method, config['delta'], config['kl_ceiling'],
                    config['penalty'], config['nominal_rate'], config['skill_budget_fraction'])
                np.testing.assert_array_equal(final, states[t+1, i])
                np.testing.assert_array_equal(skill, skills[t, i])
                np.testing.assert_array_equal([info[k] for k in METRICS], events[t, i])
    with (output/'data/summary.csv').open() as file:
        saved = list(csv.DictReader(file))
    assert len(saved) == n
    for expected, actual in zip(summary, saved):
        for key, value in expected.items():
            if isinstance(value, (float, np.floating)):
                assert float(actual[key]) == value, key
            else:
                assert actual[key] == ('' if value is None else str(value)), key
    with gzip.open(output/'data/learning.csv.gz', 'rt') as file:
        rows = 0
        for row in csv.DictReader(file):
            t, i = divmod(rows, n)
            assert int(row['step']) == t and row['method'] == config['methods'][i]
            for key in ['objective','failure_rate','skill_cost','safe_max_speed']:
                assert float(row[key]) == s[key][t, i]
            rows += 1
    assert rows == (updates+1)*n
    with gzip.open(output/'data/conditional_skill.csv.gz', 'rt') as file:
        per_speed = 0
        for row in csv.DictReader(file):
            per_state, j = divmod(per_speed, 5); t, i = divmod(per_state, n)
            assert int(row['step']) == t and row['method'] == config['methods'][i]
            assert float(row['conditional_failure']) == s['conditional'][t, i, j]
            per_speed += 1
    assert per_speed == rows*5
    assert json.loads((output/'data/finite_sample_decision.json').read_text()) == finite_sample_decision(config, summary)
    return dict(complete=True, conditions=n, iterations_per_condition=updates, budget_iterations=updates*n,
        saved_states=rows, per_speed_records=per_speed, transitions_replayed=updates*n if replay else 0,
        effective_updates=sum(r['effective_updates'] for r in summary),
        maximum_actual_kl=float(events[:, :, 0].max()), finite_sample_trigger=finite_sample_decision(config, summary)['triggered'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--no-replay', action='store_true')
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output, not args.no_replay))); return
    config = tomllib.loads((HERE/'config.toml').read_text())
    if args.updates is not None:
        config['updates'] = args.updates
    assert config['updates'] > 0
    if (args.output/'data').exists():
        raise FileExistsError('Select fresh output; preserve all existing results')
    (args.output/'data').mkdir(parents=True); (args.output/'figures').mkdir()
    started = time.perf_counter()
    states, skills, events = run(config, config['updates'])
    elapsed = time.perf_counter()-started
    export(args.output, config, states, skills, events, elapsed)
    result = verify(args.output)
    write_json(args.output/'verification.json', result)
    print(json.dumps({**result, 'calculation_seconds':elapsed, 'total_seconds':time.perf_counter()-started}))


if __name__ == '__main__':
    main()
