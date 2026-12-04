"""Compare independent command forks with and without charged pretraining."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from run_skill_factorial import verify,read_csv,csv_write,write_json,source_name
from analyze_skill_factorial import bootstrap,verify_analysis,safety_tables


def main():
    checked=verify(HERE)
    replay=json.loads((HERE/'data/replay_verification.json').read_text())
    assert replay['recorded_replayed_transitions']==checked['budget_iterations']==160000
    assert replay['all_transitions_replayed']
    verify_analysis(HERE.parent)
    rows=read_csv(HERE/'data/summary.csv');out=HERE/'analysis'
    for folder in ['data','figures']:(out/folder).mkdir(exist_ok=True,parents=True)
    suites=[]
    for mode in ['frozen','relearn']:
        for seed in range(20):
            chosen=[r for r in rows if r['control_mode']==mode and int(r['seed'])==seed]
            assert len(chosen)==4 and all(int(r['pretraining_observations'])==0 for r in chosen)
            good=all(r['maintained_success']!='' for r in chosen)
            obs=sum(int(r['adaptation_observations_to_success']) if r['maintained_success']!='' else int(r['observations']) for r in chosen)
            failures=sum(int(r['sampled_failures_to_success']) if r['maintained_success']!='' else int(r['sampled_failures']) for r in chosen)
            suites.append(dict(seed=seed,method='scratch',control_mode=mode,all_commands_success=good,
                commands_censored=sum(r['maintained_success']=='' for r in chosen),
                pretraining_observations=0,pretraining_failures=0,restricted_adaptation_observations=obs,
                restricted_total_observations=obs,total_observations_to_success=obs if good else None,
                full_budget_total_observations=sum(int(r['observations']) for r in chosen),
                restricted_total_sampled_failures=failures,full_budget_total_sampled_failures=sum(int(r['sampled_failures']) for r in chosen),
                zero_shot_worst_failure=max(float(r['zero_shot_failure']) for r in chosen),
                zero_shot_all_commands_safe=all(float(r['zero_shot_failure'])<=.05 for r in chosen)))
    csv_write(out/'data/suites.csv',suites)
    all_suites=[*read_csv(HERE.parent/'analysis/data/suites.csv'),*suites]
    csv_write(out/'data/all_suites.csv',all_suites)
    summary=[]
    for method in sorted({r['method'] for r in all_suites}):
        for mode in ['frozen','relearn']:
            chosen=[r for r in all_suites if r['method']==method and r['control_mode']==mode]
            summary.append(dict(method=method,control_mode=mode,seeds=len(chosen),
                all_commands_success=sum(str(r['all_commands_success'])=='True' for r in chosen),
                commands_censored=sum(int(r['commands_censored']) for r in chosen),
                restricted_total_observations_mean=float(np.mean([float(r['restricted_total_observations']) for r in chosen])),
                restricted_adaptation_observations_mean=float(np.mean([float(r['restricted_adaptation_observations']) for r in chosen])),
                restricted_total_sampled_failures_mean=float(np.mean([float(r['restricted_total_sampled_failures']) for r in chosen]))))
    csv_write(out/'data/total_comparison.csv',summary)
    contrasts=[]
    for method in ['M00','M01','M10','M11']:
        for key in ['restricted_total_observations','restricted_total_sampled_failures']:
            delta=[]
            for seed in range(20):
                a=next(r for r in all_suites if r['method']==method and r['control_mode']=='relearn' and int(r['seed'])==seed)
                b=next(r for r in suites if r['control_mode']=='relearn' and r['seed']==seed)
                assert str(a['all_commands_success'])=='True' and b['all_commands_success']
                delta.append(float(a[key])-float(b[key]))
            mean,lo,hi=bootstrap(delta)
            contrasts.append(dict(control_mode='relearn',contrast=method+'-scratch',metric=key,seeds=20,mean=mean,lower95=lo,upper95=hi))
    csv_write(out/'data/contrasts.csv',contrasts)
    command=[]
    for mode in ['frozen','relearn']:
        for cmd in [.25,.5,.75,1.]:
            chosen=[r for r in rows if r['control_mode']==mode and float(r['command'])==cmd]
            command.append(dict(control_mode=mode,command=cmd,seeds=len(chosen),
                successes=sum(r['maintained_success']!='' for r in chosen),
                frozen_infeasible=sum(float(r['frozen_optimal_objective'])<.95 for r in chosen),
                frozen_optimal_objective=float(chosen[0]['frozen_optimal_objective']),
                zero_shot_failure=float(chosen[0]['zero_shot_failure']),
                final_objective_mean=float(np.mean([float(r['final_objective']) for r in chosen])),
                final_failure_mean=float(np.mean([float(r['final_failure_rate']) for r in chosen]))))
    csv_write(out/'data/by_command.csv',command);safety_tables(rows,out)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,mode in zip(axes,['frozen','relearn']):
        chosen=[r for r in summary if r['control_mode']==mode]
        bars=ax.bar([r['method'] for r in chosen],[r['restricted_total_observations_mean'] for r in chosen])
        for bar,r in zip(bars,chosen):
            if r['all_commands_success']<r['seeds']:bar.set_hatch('//')
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{r['all_commands_success']}/{r['seeds']}",ha='center',va='bottom',fontsize=8)
        ax.set_title(mode+' / successes above bars; hatched = censored')
        ax.set_ylabel('pretraining once + four command forks / observations')
        ax.set_ylim(0,1800000);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/total_comparison.png',dpi=140);plt.close(fig)
    inputs=[Path(__file__),HERE/'manifest.json',HERE.parent/'analysis/manifest.json']
    write_json(out/'data/validation.json',dict(**checked,all_transitions_replayed=160000,
        bootstrap='4096 percentile resamples by seed, RNG20261204; descriptive, no multiplicity correction',
        inputs={source_name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        limits=['Independent command forks; not sequential reuse of one adaptive controller.',
                'Censored frozen runs are not successful low-cost adaptations.',
                'Only four known commands and full 5000-update pretraining budget tested.']))
    write_json(out/'manifest.json',dict(complete=True,sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data','figures'] for p in (out/folder).rglob('*') if p.is_file()}))
    print(json.dumps(summary))


if __name__=='__main__':main()
