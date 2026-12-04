"""Postprocess immutable factorial/transfer archives into separate analyses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_lab.algorithms.risky_progress_factorial import upper_table
from rl_lab.algorithms.risky_progress_skill import V,FAILURE,MU
from run_skill_factorial import HERE,ROOT,FOLDERS,read_csv,write_json,csv_write,evaluate,verify,source_name


def number(row,key):return float(row[key])


def aggregate(rows,keys,metrics):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for values,chosen in groups.items():
        row=dict(zip(keys,values));row['conditions']=len(chosen)
        for key in metrics:
            data=np.array([number(r,key) for r in chosen])
            row[key+'_mean']=float(data.mean());row[key+'_std']=float(data.std(ddof=1 if len(data)>1 else 0))
        row['successes']=sum(r['maintained_success']!='' for r in chosen)
        row['all_speeds_safe']=sum(r['final_all_speeds_safe']=='True' for r in chosen)
        result.append(row)
    return result


def bootstrap(values,seed=20261204):
    rng=np.random.default_rng(seed);v=np.asarray(values,dtype=float)
    estimates=v[rng.integers(0,len(v),size=(4096,len(v)))].mean(-1)
    lo,hi=np.quantile(estimates,[.025,.975])
    return float(v.mean()),float(lo),float(hi)


def prepare(stage):
    raw=HERE/FOLDERS[stage];verified=verify(raw)
    seal=json.loads((raw/'data/replay_verification.json').read_text())
    assert seal['all_transitions_replayed'] and seal['recorded_replayed_transitions']==verified['budget_iterations']
    assert seal['verification_source_sha256']==verified['verification_source_sha256']
    out=raw/'analysis'
    for folder in ['data','figures']:(out/folder).mkdir(parents=True,exist_ok=True)
    run=json.loads((raw/'data/run.json').read_text())
    return raw,out,run,read_csv(raw/'data/summary.csv'),verified


def finalize(raw,out,result,extra_inputs=()):
    sources=[Path(__file__).resolve(),raw/'manifest.json',raw/'data/run.json',raw/'data/summary.csv',*extra_inputs]
    write_json(out/'data/run.json',dict(input_sha256={source_name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_data_unchanged=True,
        bootstrap='4096 percentile resamples of seed blocks, RNG20261204; descriptive intervals, no multiplicity correction'))
    write_json(out/'data/validation.json',result)
    write_json(out/'manifest.json',dict(complete=True,sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data','figures'] for p in (out/folder).rglob('*') if p.is_file()}))
    verify_analysis(raw)
    return result


def safety_tables(rows,out):
    grouped=[]
    for method in sorted({r['method'] for r in rows}):
        chosen=[r for r in rows if r['method']==method]
        grouped.append(dict(method=method,conditions=len(chosen),
            point_accepted=sum(int(r['accepted_proposals']) for r in chosen),
            ucb_would_accept=sum(int(r['ucb_would_accept']) for r in chosen),
            point_accepted_true_unsafe=sum(int(r['point_accepted_true_unsafe']) for r in chosen),
            ucb_passed_true_unsafe=sum(int(r['ucb_passed_true_unsafe']) for r in chosen)))
    csv_write(out/'data/candidate_safety.csv',grouped)
    table=[]
    for n in [64,128]:
        upper=upper_table(n)
        for k in range(n+1):table.append(dict(n=n,failures=k,point=k/n,one_sided_95_upper=upper[k],
            point_pass=bool(k/n<=.05),upper_pass=bool(upper[k]<=.05)))
    csv_write(out/'data/binomial_checks.csv',table)


def pretrain_analysis():
    raw,out,run,rows,verified=prepare('pretrain');config=run['config'];methods=config['methods']
    keys=['final_objective','final_failure_rate','final_skill_cost','final_worst_conditional','failure_max',
          'cumulative_violation','mean_skill_ess','mean_unobserved_reference_mass','maximum_unsupported_reference_mass',
          'reference_training_failures','execution_training_failures','assessment_failures']
    result=aggregate(rows,['method'],keys);csv_write(out/'data/aggregate.csv',result)
    curves={m:{k:[] for k in ['objective','failure_rate','skill_cost','skill_ess','unobserved']} for m in methods}
    profiles=[]
    for seed in config['seeds']:
        cases=json.loads((raw/f'data/cases_{seed:02d}.json').read_text())
        data=np.load(raw/f'data/seed_{seed:02d}.npz');s=evaluate(data['states'],cases)
        for i,c in enumerate(cases):
            m=c['method']
            for key in ['objective','failure_rate','skill_cost']:curves[m][key].append(s[key][:,i])
            curves[m]['skill_ess'].append(np.r_[data['events'][:,i,11],data['events'][-1,i,11]])
            curves[m]['unobserved'].append(np.r_[data['events'][:,i,13],data['events'][-1,i,13]])
            for j in range(1,5):profiles.append(dict(seed=seed,method=m,speed=V[j],conditional_failure=s['conditional'][-1,i,j],
                execution_probability=s['pv'][-1,i,j],historical=False))
    # Historical references are preserved, not added to factorial contrasts.
    old=HERE/'reference_skill/sampled';old_summary=read_csv(old/'data/summary.csv');old_states=np.load(old/'data/states.npz')['states']
    old_curves={}
    from rl_lab.algorithms.risky_progress_learning import normalize
    p=normalize(old_states);cv=(p[:,:,1:]*FAILURE).sum(-1)
    for m in ['V3','V4']:
        idx=np.array([seed*5+int(m[1]) for seed in range(5)])
        old_curves[m]=dict(objective=p[:,idx,0]@V,failure_rate=(p[:,idx,0]*cv[:,idx]).sum(-1),skill_cost=cv[:,idx]@MU)
        for seed,i in enumerate(idx):
            for j in range(1,5):profiles.append(dict(seed=seed,method=m,speed=V[j],conditional_failure=cv[-1,i,j],
                execution_probability=p[-1,i,0,j],historical=True))
    historical=[]
    for m in ['V3','V4']:
        chosen=[r for r in old_summary if r['method']==m]
        historical.append(dict(method=m,seeds=5,observations_per_condition=1280000,
            final_objective_mean=float(np.mean([number(r,'final_objective') for r in chosen])),
            final_failure_rate_mean=float(np.mean([number(r,'final_failure_rate') for r in chosen])),
            final_skill_cost_mean=float(np.mean([number(r,'final_skill_cost') for r in chosen])),
            protocol='archived V3/V4; different metric/update/assessment; descriptive reference only'))
    csv_write(out/'data/historical_controls.csv',historical);csv_write(out/'data/final_profiles.csv',profiles)
    contrasts={'data_without_skill':[-1,0,1,0],'data_with_skill':[0,-1,0,1],
        'objective_on_policy':[-1,1,0,0],'objective_mixture':[0,0,-1,1],'interaction':[1,-1,-1,1]}
    comparison=[];per_seed=[]
    for metric_key in ['final_skill_cost','final_worst_conditional','final_objective','final_failure_rate']:
        values=np.array([[number(next(r for r in rows if int(r['seed'])==seed and r['method']==m),metric_key)
                         for m in methods] for seed in config['seeds']])
        for name,weights in contrasts.items():
            delta=values@weights;mean,lo,hi=bootstrap(delta)
            comparison.append(dict(metric=metric_key,contrast=name,seeds=len(delta),mean=mean,lower95=lo,upper95=hi))
            per_seed.extend(dict(seed=seed,metric=metric_key,contrast=name,difference=float(delta[i])) for i,seed in enumerate(config['seeds']))
    csv_write(out/'data/factorial_contrasts.csv',comparison);csv_write(out/'data/seed_contrasts.csv',per_seed)
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax,key in zip(axes.flat,['objective','failure_rate','skill_cost','skill_ess','unobserved']):
        for m in methods:
            values=np.array(curves[m][key]);mean=values.mean(0);sd=values.std(0,ddof=1)
            x=np.arange(len(mean))*256;ax.plot(x,mean,label=m);ax.fill_between(x,mean-sd,mean+sd,alpha=.12)
        if key in ['objective','failure_rate','skill_cost']:
            for m in ['V3','V4']:ax.plot(np.arange(old_states.shape[0])*256,old_curves[m][key].mean(-1),linestyle='--',alpha=.6,label=m+' archive n=5')
        ax.set_title(key+' / mean ± SD');ax.grid(alpha=.2);ax.set_xlabel('all observations incl. assessments')
    axes[0,0].legend(fontsize=7)
    for m in methods:
        vals=np.array(curves[m]['skill_cost']);axes[1,2].plot(np.arange(len(vals[0]))*256,vals.mean(0)-.0125,label=m)
    axes[1,2].set_title('reference skill cost minus minimum .0125');axes[1,2].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/learning.png',dpi=140);plt.close(fig)
    safety_tables(rows,out)
    return finalize(raw,out,dict(**verified,all_transitions_replayed=400000,primary_contrasts_prespecified=True,
        historical_conditions_reused=10,historical_seeds_per_method=5,automatic_experience_generation_tested=False,
        limits=['Reference-control Fisher and joint objective differ from archived V3/V4.',
                'Importance support and ESS are both reported; high observed ESS does not establish coverage.',
                'UCB comparison uses archived proposals only, not an alternate trained policy or sequential guarantee.']),
        [old/'data/states.npz',old/'data/summary.csv'])


def transfer_analysis():
    raw,out,run,rows,verified=prepare('transfer')
    keys=['final_objective','final_failure_rate','final_skill_cost','failure_max','cumulative_violation',
          'sampled_failures','zero_shot_failure','frozen_optimal_objective']
    groups=aggregate(rows,['method','command','control_mode'],keys)
    for group in groups:
        chosen=[r for r in rows if all(r[k]==group[k] for k in ['method','command','control_mode'])]
        success=[int(r['adaptation_observations_to_success']) for r in chosen if r['maintained_success']!='']
        capped=[int(r['adaptation_observations_to_success']) if r['maintained_success']!='' else int(r['observations']) for r in chosen]
        group['successful_observations_median']=float(np.median(success)) if success else None
        group['restricted_observations_mean']=float(np.mean(capped))
        group['frozen_target_infeasible']=sum(float(r['frozen_optimal_objective'])<.95 for r in chosen) if group['control_mode']=='frozen' else 0
    csv_write(out/'data/by_command.csv',groups)
    suites=[]
    for method in sorted({r['method'] for r in rows}):
        for mode in ['frozen','relearn']:
            seeds=sorted({int(r['seed']) for r in rows if r['method']==method})
            for seed in seeds:
                chosen=[r for r in rows if r['method']==method and r['control_mode']==mode and int(r['seed'])==seed]
                assert len(chosen)==4
                before={int(r['pretraining_observations']) for r in chosen};assert len(before)==1
                failures_before={int(r['pretraining_sampled_failures']) for r in chosen};assert len(failures_before)==1
                before=before.pop();f_before=failures_before.pop();good=all(r['maintained_success']!='' for r in chosen)
                obs=sum(int(r['adaptation_observations_to_success']) if r['maintained_success']!='' else int(r['observations']) for r in chosen)
                fs=sum(int(r['sampled_failures_to_success']) if r['maintained_success']!='' else int(r['sampled_failures']) for r in chosen)
                suites.append(dict(seed=seed,method=method,control_mode=mode,all_commands_success=good,
                    commands_censored=sum(r['maintained_success']=='' for r in chosen),pretraining_observations=before,
                    pretraining_failures=f_before,restricted_adaptation_observations=obs,
                    restricted_total_observations=before+obs,total_observations_to_success=before+obs if good else None,
                    full_budget_total_observations=before+sum(int(r['observations']) for r in chosen),
                    restricted_total_sampled_failures=f_before+fs,full_budget_total_sampled_failures=f_before+sum(int(r['sampled_failures']) for r in chosen),
                    zero_shot_worst_failure=max(number(r,'zero_shot_failure') for r in chosen),
                    zero_shot_all_commands_safe=all(number(r,'zero_shot_failure')<=.05 for r in chosen)))
    csv_write(out/'data/suites.csv',suites)
    suite_summary=[]
    for method in sorted({r['method'] for r in suites}):
        for mode in ['frozen','relearn']:
            chosen=[r for r in suites if r['method']==method and r['control_mode']==mode]
            suite_summary.append(dict(method=method,control_mode=mode,seeds=len(chosen),
                all_commands_success=sum(r['all_commands_success'] for r in chosen),
                zero_shot_all_commands_safe=sum(r['zero_shot_all_commands_safe'] for r in chosen),
                restricted_total_observations_mean=float(np.mean([r['restricted_total_observations'] for r in chosen])),
                restricted_adaptation_observations_mean=float(np.mean([r['restricted_adaptation_observations'] for r in chosen])),
                restricted_total_sampled_failures_mean=float(np.mean([r['restricted_total_sampled_failures'] for r in chosen])),
                zero_shot_worst_failure_mean=float(np.mean([r['zero_shot_worst_failure'] for r in chosen]))))
    csv_write(out/'data/suite_summary.csv',suite_summary)
    differences=[]
    for mode in ['frozen','relearn']:
        for key in ['restricted_total_observations','restricted_total_sampled_failures','zero_shot_worst_failure']:
            values=[]
            for seed in range(20):
                first=next(r for r in suites if r['method']=='M00' and r['control_mode']==mode and r['seed']==seed)
                last=next(r for r in suites if r['method']=='M11' and r['control_mode']==mode and r['seed']==seed)
                values.append(last[key]-first[key])
            mean,lo,hi=bootstrap(values)
            differences.append(dict(control_mode=mode,metric=key,contrast='M11-M00',mean=mean,lower95=lo,upper95=hi))
    csv_write(out/'data/transfer_contrasts.csv',differences)
    zero=[]
    for r in rows:
        if r['control_mode']=='frozen':zero.append(dict(seed=r['seed'],method=r['method'],command=r['command'],
            forced_command_objective=1.,conditional_failure=r['zero_shot_failure'],frozen_optimal_objective=r['frozen_optimal_objective']))
    csv_write(out/'data/zero_shot.csv',zero)
    # Compute seed-block curves: commands are not independent seed replicates.
    curves={}
    for seed in run['config']['seeds']:
        cases=json.loads((raw/f'data/cases_{seed:02d}.json').read_text());d=np.load(raw/f'data/seed_{seed:02d}.npz');s=evaluate(d['states'],cases)
        for method in {c['method'] for c in cases}:
            for mode in ['frozen','relearn']:
                idx=[i for i,c in enumerate(cases) if c['method']==method and c['control_mode']==mode]
                for key in ['objective','failure_rate','skill_cost']:
                    curves.setdefault((method,mode,key),[]).append(s[key][:,idx].mean(-1))
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for col,mode in enumerate(['frozen','relearn']):
        for row,key in enumerate(['objective','failure_rate','skill_cost']):
            for method in ['M00','M01','M10','M11','V3','V4']:
                vals=np.array(curves[(method,mode,key)]);mean=vals.mean(0);sd=vals.std(0,ddof=1)
                x=np.arange(len(mean))*256
                axes[row,col].plot(x,mean,label=method,linestyle='--' if method.startswith('V') else '-')
                if method.startswith('M'):axes[row,col].fill_between(x,mean-sd,mean+sd,alpha=.1)
            axes[row,col].set_title(mode+' / '+key);axes[row,col].grid(alpha=.2);axes[row,col].set_xlabel('adaptation observations incl. assessments')
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'figures/adaptation.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for col,mode in enumerate(['frozen','relearn']):
        chosen=[r for r in suite_summary if r['control_mode']==mode]
        axes[col].bar([r['method'] for r in chosen],[r['restricted_total_observations_mean'] for r in chosen])
        axes[col].axhline(1280000,color='grey',linestyle=':');axes[col].set_title(mode+' / pretrain once + four adaptations')
        axes[col].set_ylabel('restricted total observations (censoring retained)')
    fig.tight_layout();fig.savefig(out/'figures/total_experience.png',dpi=140);plt.close(fig)
    safety_tables(rows,out)
    return finalize(raw,out,dict(**verified,all_transitions_replayed=720000,independent_pretraining_sources=90,
        new_factorial_sources=80,historical_sources=10,commands_per_source=4,control_modes=2,
        experience_ledger_verified=True,maximum_full_budget_suite_observations=2304000,
        limits=['Each command adapts an independent copy of one source checkpoint, not a jointly trained multi-command controller.',
                'Historical references have5 seeds and a different pretraining optimizer; factorial methods have20 seeds.',
                'UCB comparison is post-hoc on fixed candidate data; no alternate safety-trained policy is claimed.',
                'Analytic evaluation/model truth is not used for learning but is not a real-world zero-cost certificate.']))


def verify_analysis(raw):
    out=raw/'analysis'
    for name,digest in json.loads((out/'manifest.json').read_text())['sha256'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
    info=json.loads((out/'data/run.json').read_text())
    for name,digest in info['input_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    assert info['analysis_source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return json.loads((out/'data/validation.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['pretrain','transfer','both'],default='both');p.add_argument('--verify',action='store_true');args=p.parse_args()
    result={}
    for stage in (['pretrain','transfer'] if args.stage=='both' else [args.stage]):
        result[stage]=verify_analysis(HERE/FOLDERS[stage]) if args.verify else (pretrain_analysis() if stage=='pretrain' else transfer_analysis())
    print(json.dumps(result))
