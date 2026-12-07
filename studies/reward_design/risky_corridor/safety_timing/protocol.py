"""Scientific path aliases, predeclared selections and switching criteria."""
import json
from pathlib import Path
import numpy as np
from studies.reward_design.risky_corridor.safety_timing.run_experiment import ROOT
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows
from studies.reward_design.risky_corridor.constrained_updates.analyze_results import wilson_upper


def history(seed):
    folder=ROOT/'runs/corridor-staged-safety/kl'
    rec=next(r for r in json.loads((folder/'conditions.json').read_text()) if r['method']=='T2' and r['seed']==seed and r['kl_limit']==.01)
    return dict(history=True,folder=folder.relative_to(ROOT).as_posix(),tag=rec['tag'],seed=seed,
        pretraining=60,budget=1000,kl=.01,dynamics='E1',kind='suffix')


def read_path(desc):
    folder=ROOT/desc['folder'];seed=desc['seed']
    if desc['history']:
        rec=next(r for r in json.loads((folder/'conditions.json').read_text()) if r['tag']==desc['tag'])
        return dict(record=rec,evaluation=rows(folder/rec['evaluation_file']),diagnostics=rows(folder/rec['diagnostics_file']),
            checkpoint=rec['checkpoint'],prefix_steps=rec['source']['pretraining_executed_steps'],prefix_failures=rec['source']['pretraining_failures'])
    rec=next(r for r in json.loads((folder/'conditions.json').read_text()) if r['seed']==seed)
    return dict(record=rec,evaluation=rows(folder/f'evaluation-seed{seed}.csv'),
        diagnostics=rows(folder/f'diagnostics-seed{seed}.csv') if rec['post_updates'] else [],checkpoint=rec['final_checkpoint'],
        prefix_steps=rec['source']['executed_steps'] if rec['source'] else 0,prefix_failures=rec['source']['failures'] if rec['source'] else 0)


def final(desc,noise=1.):
    path=read_path(desc);ev=[r for r in path['evaluation'] if float(r['noise'])==noise]
    return max(ev,key=lambda r:int(r['post_step']))


def joint(r):return float(r['progress'])>=35 and int(r['failure_count'])<=.05*int(r['episodes'])


def score(descs):
    values=[final(d) for d in descs]
    return dict(mean_progress=float(np.mean([float(r['progress']) for r in values])),mean_failure=float(np.mean([float(r['failure']) for r in values])),
        joint_seeds=sum(joint(r) for r in values),wilson_seeds=sum(wilson_upper(int(r['failure_count']),int(r['episodes']))<=.05 for r in values))


def select_timing(cohorts):
    scores={name:score(cohorts[name]) for name in ['S0','S1','S2','S3','S4','S5']}
    qualified=[name for name,s in scores.items() if s['joint_seeds']==5]
    fallback=[name for name,s in scores.items() if s['mean_failure']<=.05]
    candidates=qualified or fallback or list(scores)
    name=max(candidates,key=lambda key:(scores[key]['mean_progress'],-int(key[1:])))
    return dict(pretraining=int(name[1:])*20,cohort=name,validated=bool(qualified),scores=scores,
        rule='largest_mean_progress_among_all5_joint_pass_schedules_else_point_feasible_fallback')


def select_budget(cohorts):
    names=['L0','L1','L2','L3'];budgets=[0,128,256,1000];scores={n:score(cohorts[n]) for n in names}
    reference=scores['L3']['mean_progress']
    qualified=[(name,b) for name,b in zip(names,budgets) if scores[name]['joint_seeds']==5 and scores[name]['mean_progress']>=.95*reference]
    name,budget=qualified[0] if qualified else ('L3',1000)
    return dict(budget=budget,cohort=name,validated=bool(qualified),scores=scores,
        rule='smallest_budget_with_all5_joint_pass_and_progress_ge95percent_L3_else_reference1000')


def switches(folder):
    data=rows(folder/'decisions.csv');result=[]
    for seed in range(5):
        for method in ['D0','D1','D2','D3']:
            selected=120;trigger=False
            for step in range(0,121,20):
                actual=next(r for r in data if int(r['seed'])==seed and int(r['step'])==step and r['kind']=='actual')
                skill=next(r for r in data if int(r['seed'])==seed and int(r['step'])==step and r['kind']=='skill')
                ok=(step==60 if method=='D0' else float(actual['progress'])>=50 if method=='D1' else
                    int(skill['failure_count'])<=.05*int(skill['episodes']) if method=='D2' else
                    float(actual['progress'])>=50 and int(skill['failure_count'])<=.05*int(skill['episodes']))
                if ok:selected=step;trigger=True;break
            kinds=[] if method=='D0' else ['actual'] if method=='D1' else ['skill'] if method=='D2' else ['actual','skill']
            used=[r for r in data if int(r['seed'])==seed and int(r['step'])<=selected and r['kind'] in kinds]
            result.append(dict(method=method,seed=seed,pretraining=selected,triggered=trigger,
                controller_episodes=sum(int(r['episodes']) for r in used),controller_executed_steps=sum(int(r['executed_steps']) for r in used),
                controller_failures=sum(int(r['failure_count']) for r in used)))
    return result


def curriculum_gate(cohorts):
    reference=score(cohorts['D0'])['mean_progress'];scores={name:score(cohorts[name]) for name in ['D2','D3']}
    names=[name for name,r in scores.items() if r['joint_seeds']==5 and r['mean_progress']>=.95*reference]
    return dict(authorized=bool(names),qualifying_methods=names,scores=scores,reference_progress=reference,
        rule='D2_or_D3_all5_joint_pass_and_progress_ge95percent_D0',statistical_guarantee=False)
