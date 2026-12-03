"""Full sampled replay and capability/experience accounting analysis."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_lab.algorithms.risky_progress_skill import V, FAILURE
from run_experiment import HERE, evaluate, verify, write_json, csv_write, labels_for


def main():
    config=json.loads((HERE/'data/run.json').read_text())['config']
    checks=[verify(HERE,replay=True,seed=seed) for seed in config['seeds']]
    assert sum(c['transitions_replayed'] for c in checks)==125000
    data=np.load(HERE/'data/states.npz');states=data['states'];events=data['events'];s=evaluate(states)
    labels=labels_for(config);final=[]
    from rl_lab.algorithms.risky_progress_learning import normalize
    probabilities=normalize(states[-1])
    for i,(seed,method) in enumerate(labels):
        for j in range(1,5):
            final.append(dict(seed=seed,method=method,speed=V[j],conditional_failure=s['conditional'][-1,i,j],
                execution_probability=s['pv'][-1,i,j],optimal_floor=.02*V[j],
                optimal_control_probability=probabilities[i,j+1,int(np.argmin(FAILURE[j]))]))
    csv_write(HERE/'data/final_skill.csv',final)
    with (HERE/'data/summary.csv').open() as file:summary=list(csv.DictReader(file))
    with (HERE/'data/aggregate.csv').open() as file:aggregate=list(csv.DictReader(file))
    for actual in aggregate:
        chosen=[r for r in summary if r['method']==actual['method']]
        for key in ['final_objective','final_failure_rate','final_skill_cost','failure_max','cumulative_violation']:
            values=[float(r[key]) for r in chosen]
            assert float(actual[key+'_mean'])==float(np.mean(values))
            assert float(actual[key+'_std'])==float(np.std(values,ddof=1))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method in ['V3','V4']:
        indices=[i for i,l in enumerate(labels) if l[1]==method]
        profile=s['conditional'][-1,indices,1:]
        axes[0].errorbar(V[1:],profile.mean(0),yerr=profile.std(0,ddof=1),marker='o',capsize=3,label=method)
        values=s['skill_cost'][:,indices]
        axes[1].plot(np.arange(len(states))*config['observations_per_iteration'],values.mean(-1),label=method)
    axes[0].axhline(.05,color='grey',linestyle=':');axes[0].set_xlabel('speed');axes[0].set_ylabel('final conditional failure mean ± SD')
    axes[1].set_xlabel('total observations incl. assessments + skill');axes[1].set_ylabel('reference skill cost')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(HERE/'figures/final_skill.png',dpi=140);plt.close(fig)
    write_json(HERE/'data/replay_checks.json',checks)
    analysis=dict(complete=True,conditions=25,budget_iterations=125000,total_observations=32000000,
        observations_per_condition=1280000,training_observations_per_condition=640000,
        assessment_observations_per_condition=640000,reference_observations_per_v4_condition=320000,
        all_transitions_replayed=125000,saved_states=125025,
        effective_updates=sum(int(r['effective_updates']) for r in summary),
        maximum_actual_kl=float(events[:,:,0].max()),
        all_nonzero_speeds_safe={m:sum(r['final_all_nonzero_speeds_safe']=='True' for r in summary if r['method']==m) for m in config['methods']},
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        failed_count_dtype_pilot_excluded=True,
        limits=['Five seeds, exploratory follow-up; exact-stage prespecified efficiency gate was false.',
                'Candidate cost assessments are finite samples, not true safety certificates.',
                'Extra reference objective, reference Fisher and split KL budgets prevent attribution to data coverage alone.',
                'Known policy Fisher/KL are exact; simulator truth is not used in gradients or acceptance.',
                'Exact and sampled CPO variants differ in cost assessment/restoration; not a pure estimator ablation.',
                'Equal total observations includes all training and assessments, not equal useful gradient information.'])
    write_json(HERE/'data/analysis.json',analysis)
    manifest=json.loads((HERE/'manifest.json').read_text())
    additions=['data/final_skill.csv','data/replay_checks.json','data/analysis.json','figures/final_skill.png']
    for name,digest in manifest['sha256'].items():
        if name not in additions:assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    manifest['sha256'].update({name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in additions})
    write_json(HERE/'manifest.json',manifest)
    print(json.dumps(analysis))


if __name__=='__main__':main()
