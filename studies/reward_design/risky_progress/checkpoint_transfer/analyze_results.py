"""Checkpoint skill, four-command adaptation and full experience accounting."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(BASE))
from run_skill_factorial import ROOT,verify,read_csv,csv_write,write_json,source_name,evaluate
from analyze_skill_factorial import bootstrap
from rl_lab.algorithms.risky_progress_skill import statistics


def main():
    verified=verify(HERE);seal=json.loads((HERE/'data/replay_verification.json').read_text())
    assert seal['recorded_replayed_transitions']==1280000 and seal['all_transitions_replayed']
    rows=read_csv(HERE/'data/summary.csv')
    for r in rows:r['method'],step=r['method'].split('@');r['checkpoint_step']=int(step)
    for r in read_csv(BASE/'skill_transfer/data/summary.csv'):
        if r['method'] in ['M00','M11']:r['checkpoint_step']=5000;rows.append(r)
    scratch=read_csv(BASE/'skill_transfer/scratch/data/summary.csv')
    for r in scratch:r['checkpoint_step']=0
    all_rows=[*rows,*scratch];out=HERE/'analysis'
    for folder in ['data','figures']:(out/folder).mkdir(parents=True,exist_ok=True)
    suites=[]
    for r in all_rows:
        key=(r['method'],r['checkpoint_step'],r['control_mode'],int(r['seed']))
        if any((s['method'],s['checkpoint_step'],s['control_mode'],s['seed'])==key for s in suites):continue
        chosen=[v for v in all_rows if (v['method'],v['checkpoint_step'],v['control_mode'],int(v['seed']))==key]
        assert len(chosen)==4
        good=all(v['maintained_success']!='' for v in chosen)
        pre={int(v['pretraining_observations']) for v in chosen};assert len(pre)==1
        pre=pre.pop();fpre=int(chosen[0]['pretraining_sampled_failures'])
        obs=sum(int(v['adaptation_observations_to_success']) if v['maintained_success']!='' else int(v['observations']) for v in chosen)
        f=sum(int(v['sampled_failures_to_success']) if v['maintained_success']!='' else int(v['sampled_failures']) for v in chosen)
        suites.append(dict(method=key[0],checkpoint_step=key[1],control_mode=key[2],seed=key[3],
            all_commands_success=good,censored_commands=sum(v['maintained_success']=='' for v in chosen),
            pretraining_observations=pre,adaptation_observations=obs,total_observations=pre+obs,total_failures=fpre+f,
            zero_shot_all_safe=all(float(v['zero_shot_failure'])<=.05 for v in chosen),
            frozen_infeasible_commands=sum(float(v['frozen_optimal_objective'])<.95 for v in chosen)))
    csv_write(out/'data/suites.csv',suites)
    summary=[]
    for method in ['M00','M11','scratch']:
        for step in ([100,250,500,1000,5000] if method!='scratch' else [0]):
            for mode in ['frozen','relearn']:
                chosen=[s for s in suites if s['method']==method and s['checkpoint_step']==step and s['control_mode']==mode]
                summary.append(dict(method=method,checkpoint_step=step,control_mode=mode,seeds=len(chosen),
                    successes=sum(s['all_commands_success'] for s in chosen),censored_commands=sum(s['censored_commands'] for s in chosen),
                    zero_shot_all_safe=sum(s['zero_shot_all_safe'] for s in chosen),
                    **{k+'_mean':float(np.mean([s[k] for s in chosen])) for k in ['pretraining_observations','adaptation_observations','total_observations','total_failures']}))
    csv_write(out/'data/summary.csv',summary)
    profiles=[]
    for seed in range(20):
        old=np.load(BASE/f'experience_ablation/data/seed_{seed:02d}.npz')
        for step in [100,250,500,1000,5000]:
            for method,index in [('M00',0),('M11',3)]:
                s=statistics(old['states'][step,index])
                profiles.append(dict(seed=seed,method=method,checkpoint_step=step,
                    objective=float(s['objective']),skill_cost=float(s['skill_cost']),failure_rate=float(s['failure_rate']),
                    **{f'conditional_v{j}':float(s['conditional'][j]) for j in range(1,5)}))
    csv_write(out/'data/checkpoint_skill.csv',profiles)
    contrasts=[]
    for method in ['M00','M11']:
        for step in [100,250,500,1000,5000]:
            chosen=[s for s in suites if s['method']==method and s['checkpoint_step']==step and s['control_mode']=='relearn']
            for metric in ['total_observations','total_failures']:
                delta=[]
                for s in chosen:
                    ref=next(v for v in suites if v['method']=='scratch' and v['seed']==s['seed'] and v['control_mode']=='relearn')
                    delta.append(s[metric]-ref[metric])
                mean,lo,hi=bootstrap(delta)
                contrasts.append(dict(method=method,checkpoint_step=step,metric=metric,contrast='pretrained minus scratch',
                    successes=sum(s['all_commands_success'] for s in chosen),mean=mean,lower95=lo,upper95=hi))
    csv_write(out/'data/contrasts.csv',contrasts)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for m in ['M00','M11']:
        for ax,metric in zip(axes[:2],['total_observations_mean','total_failures_mean']):
            selected=[s for s in summary if s['method']==m and s['control_mode']=='relearn']
            ax.plot([s['checkpoint_step']*256 for s in selected],[s[metric] for s in selected],'-o',label=m)
            for s in selected:
                if s['successes']<20:ax.annotate(str(s['successes'])+'/20',(s['checkpoint_step']*256,s[metric]))
            ref=next(s for s in summary if s['method']=='scratch' and s['control_mode']=='relearn')
            ax.axhline(ref[metric],color='grey',linestyle='--');ax.set_title(metric+' / relearn')
            ax.set_xlabel('pretraining observations');ax.grid(alpha=.2)
        steps=[100,250,500,1000,5000]
        axes[2].plot(np.array(steps)*256,[np.mean([s['skill_cost'] for s in profiles if s['method']==m and s['checkpoint_step']==step]) for step in steps],'-o',label=m)
    axes[2].set_title('reference skill cost at checkpoint');axes[2].set_xlabel('pretraining observations');axes[2].axhline(.0125,color='grey',linestyle=':')
    axes[0].legend();axes[2].legend();fig.tight_layout();fig.savefig(out/'figures/checkpoints.png',dpi=140);plt.close(fig)
    files=[Path(__file__),HERE/'manifest.json',BASE/'experience_ablation/manifest.json',BASE/'skill_transfer/manifest.json',BASE/'skill_transfer/scratch/manifest.json']
    write_json(out/'data/validation.json',dict(**verified,all_transitions_replayed=1280000,
        reused_final_adaptation_conditions=320,reused_scratch_conditions=160,new_pretraining_observations=0,
        input_sha256={source_name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        limits=['Post-hoc checkpoint selection; no held-out validation of the selected duration.',
            'Four known commands, independent policy forks; failures censored at1000 iterations.',
            'Same optional pretraining cost and required original-task training cost are distinct accounting questions.']))
    write_json(out/'manifest.json',dict(complete=True,sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data','figures'] for p in (out/folder).rglob('*') if p.is_file()}))
    print(json.dumps(summary))


if __name__=='__main__':main()
