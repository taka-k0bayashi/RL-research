"""Derive per-speed capability evidence from the exact v3 trajectories."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_lab.algorithms.risky_progress_skill import V, U, MU, FAILURE, statistics, components, initial_parameters
from run_experiment import HERE, evaluate, verify, write_csv, write_json


def analyze(output=HERE):
    verified = verify(output)
    data = np.load(output/'data/states.npz')
    states, skills, events = data['states'], data['skill_states'], data['events']
    run = json.loads((output/'data/run.json').read_text()); config = run['config']; methods = config['methods']
    s = evaluate(states)
    snapshots = []
    for t in [0, 50, 100, 200, 500, 1000, 5000]:
        for i, method in enumerate(methods):
            for j in range(1, 5):
                snapshots.append(dict(step=t, method=method, speed=V[j], velocity_probability=s['pv'][t, i, j],
                    conditional_failure=s['conditional'][t, i, j], optimal_failure_floor=.02*V[j],
                    conditional_excess_failure=s['conditional'][t, i, j]-.02*V[j],
                    optimal_control=2*V[j]-1,
                    optimal_control_probability=s['pu'][t, i, j, int(np.argmin(FAILURE[j]))]))
    write_csv(output/'data/skill_snapshots.csv', snapshots)
    acquisitions = []
    for i, method in enumerate(methods):
        for j in range(1, 5):
            good = s['conditional'][:, i, j] <= config['delta']+config['evaluation_tolerance']
            first, bad = np.flatnonzero(good), np.flatnonzero(~good)
            acquisitions.append(dict(method=method, speed=V[j],
                first_safe=int(first[0]) if len(first) else None,
                maintained_safe=int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None),
                final_conditional_failure=s['conditional'][-1, i, j],
                final_execution_probability=s['pv'][-1, i, j],
                optimal_control_probability=s['pu'][-1, i, j, int(np.argmin(FAILURE[j]))]))
    write_csv(output/'data/skill_acquisition.csv', acquisitions)
    # Same conditional policy and different execution distributions: measure
    # actual risk and reference skill, and verify the oracle Fisher cancellation.
    first = initial_parameters(); stopped = first.copy()
    stopped[0] = np.log(np.array([.9996,.0001,.0001,.0001,.0001])/.9996)
    sf, ss = statistics(first), statistics(stopped)
    cf, cs = components(sf)[2], components(ss)[2]
    assert sf['skill_cost'] == ss['skill_cost']
    np.testing.assert_array_equal(cf[1:], cs[1:])
    write_json(output/'data/occupancy_audit.json', dict(initial_actual_cost=sf['failure_rate'],
        near_stopped_actual_cost=ss['failure_rate'], initial_skill_cost=sf['skill_cost'], near_stopped_skill_cost=ss['skill_cost'],
        maximum_control_natural_direction_difference=float(abs(cf[1:]-cs[1:]).max()),
        interpretation='An exact tabular natural direction is not a simulation of missing rare-speed samples.'))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, ax in enumerate(axes.flat, start=1):
        for i, method in enumerate(methods):
            ax.plot(s['conditional'][:, i, j], label=method)
        ax.axhline(.05, color='grey', linestyle=':'); ax.axhline(.02*V[j], color='grey', linestyle='--', alpha=.5)
        ax.set_title(f'P(failure | v={V[j]})'); ax.set_xlim(0, 1000); ax.grid(alpha=.2)
    axes[0,0].legend(); fig.tight_layout(); fig.savefig(output/'figures/speed_comparison.png',dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in ['V3','V4']:
        i = methods.index(method)
        axes[0].plot(s['skill_cost'][:, i], label=method)
        axes[1].plot(s['failure_rate'][:, i], s['skill_cost'][:, i], label=method)
    axes[0].axhline(.0125,color='grey',linestyle=':'); axes[0].set_title('reference skill cost (minimum .0125)')
    axes[1].set_xlabel('actual failure'); axes[1].set_ylabel('reference skill cost')
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'figures/execution_vs_skill.png',dpi=140); plt.close(fig)
    analysis = dict(**verified, skill_cost_infimum=float(MU@FAILURE.min(-1)),
        cpo_nonlinear_restorations={m:int(events[:, i, -1].sum()) for i,m in enumerate(methods)},
        actual_cost_safeguards_verified=True, composite_kl_verified=True,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        failed_prototype_excluded=True,
        prototype_issue='Unrestored straight CPO tangent stalled at G=.3177 on curved actual-cost boundary; same restoration applied to V3/V4 before primary run.',
        limits=['Exact expectations evaluate all actions; natural Fisher cancels rare-speed occupancy factors.',
                'V4 has an extra control-training objective and a reference Fisher/KL budget: no pure data-coverage attribution.',
                'Common KL ceiling does not mean equal realized or cumulative KL.',
                'A maximum safe speed does not imply all lower speeds are safe or statistically certified.',
                'No sampled finite-experience advantage, general-MDP safety or novelty has been established.'])
    write_json(output/'data/analysis.json', analysis)
    manifest = json.loads((output/'manifest.json').read_text())
    additions = ['data/skill_snapshots.csv','data/skill_acquisition.csv','data/occupancy_audit.json',
                 'data/analysis.json','figures/speed_comparison.png','figures/execution_vs_skill.png']
    for name, digest in manifest['sha256'].items():
        if name not in additions:
            assert hashlib.sha256((output/name).read_bytes()).hexdigest() == digest
    manifest['sha256'].update({name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in additions})
    write_json(output/'manifest.json',manifest)
    print(json.dumps(analysis))


if __name__ == '__main__':
    analyze()
