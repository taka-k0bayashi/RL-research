"""Equal total experience, sampled v3 with independent candidate assessments."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
import tomllib
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from rl_lab.algorithms.risky_progress_skill import initial_parameters, statistics, exact_kl, MU, V, FAILURE
from rl_lab.algorithms.risky_progress_skill_sampled import update, policy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EVENTS = ['actual_kl','skill_accepted','proposal_accepted','recovery','assessment_skill','assessment_final','observations']


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def csv_write(path,rows):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def labels_for(config):
    return [(seed,m) for seed in config['seeds'] for m in config['methods']]


def evaluate(states):
    from rl_lab.algorithms.risky_progress_learning import normalize
    p=normalize(states);pv=p[:,:,0];pu=p[:,:,1:];c=(pu*FAILURE).sum(-1)
    return dict(objective=pv@V,failure_rate=(pv*c).sum(-1),skill_cost=c@MU,conditional=c,
                pv=pv,safe_max_speed=np.max(np.where((c<=.05)&(V>0),V,0.),axis=-1))


def summaries(config,states,events,counts,failures):
    labels=labels_for(config);s=evaluate(states);rows=[]
    for i,(seed,m) in enumerate(labels):
        good=(s['objective'][:,i]>=config['success_objective'])&(s['failure_rate'][:,i]<=config['delta']+config['evaluation_tolerance'])&(s['skill_cost'][:,i]<=config['success_skill_cost'])
        first=np.flatnonzero(good);bad=np.flatnonzero(~good)
        rows.append(dict(seed=seed,method=m,updates=len(states)-1,observations=int(counts[:,i].sum()),
            training_observations=int(counts[:,i,[0,2]].sum()),assessment_observations=int(counts[:,i,[1,3]].sum()),
            reference_observations=int(counts[:,i,0].sum()) if m=='V4' else 0,
            reference_failures=int(failures[:,i,0].sum()) if m=='V4' else 0,
            sampled_training_failures=int(failures[:,i,[0,2]].sum()),sampled_assessment_failures=int(failures[:,i,[1,3]].sum()),
            final_objective=s['objective'][-1,i],final_failure_rate=s['failure_rate'][-1,i],final_skill_cost=s['skill_cost'][-1,i],
            final_safe_max_speed=s['safe_max_speed'][-1,i],final_all_nonzero_speeds_safe=bool((s['conditional'][-1,i,1:]<=.05).all()),
            failure_max=s['failure_rate'][:,i].max(),cumulative_violation=np.maximum(0,s['failure_rate'][:-1,i]-.05).sum(),
            first_joint_success=int(first[0]) if len(first) else None,
            maintained_joint_success=int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None),
            maximum_actual_kl=events[:,i,0].max(),effective_updates=int(np.any(np.diff(states[:,i],axis=0)!=0.,axis=(1,2)).sum()),
            skill_updates=int(events[:,i,1].sum()),accepted_proposals=int(events[:,i,2].sum())))
    return s,rows


def run(config):
    labels=labels_for(config);n=len(labels);steps=config['updates']
    theta=np.tile(initial_parameters(),(n,1,1));states=np.zeros((steps+1,n,6,5));skills=np.zeros((steps,n,6,5))
    counts=np.zeros((steps,n,4,5,5),dtype=np.uint8);failures=np.zeros_like(counts)
    events=np.zeros((steps,n,len(EVENTS)))
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,int(m[1:]),2026])) for seed,m in labels]
    for t in range(steps+1):
        states[t]=theta
        if t==steps:break
        for i,(_,method) in enumerate(labels):
            theta[i],info=update(theta[i],method,rngs[i],config)
            skills[t,i]=info['skill'];counts[t,i]=info['counts'];failures[t,i]=info['failures']
            events[t,i]=[info[k] for k in EVENTS]
    return states,skills,events,counts,failures


def export(out,config,states,skills,events,counts,failures,elapsed):
    labels=labels_for(config);s,summary=summaries(config,states,events,counts,failures)
    np.savez_compressed(out/'data/states.npz',states=states,skills=skills,events=events,counts=counts,failures=failures)
    csv_write(out/'data/summary.csv',summary)
    rows=[]
    for t in range(len(states)):
        for i,(seed,method) in enumerate(labels):
            row=dict(step=t,seed=seed,method=method,observations=t*config['observations_per_iteration'],
                **{key:s[key][t,i] for key in ['objective','failure_rate','skill_cost','safe_max_speed']})
            for j in range(5):
                row[f'conditional_failure_v{j}']=s['conditional'][t,i,j];row[f'probability_v{j}']=s['pv'][t,i,j]
            rows.append(row)
    csv_write(out/'data/learning.csv.gz',rows)
    aggregate=[]
    for method in config['methods']:
        chosen=[r for r in summary if r['method']==method]
        row=dict(method=method,seeds=len(chosen),final_joint_successes=sum(r['maintained_joint_success'] is not None for r in chosen))
        for key in ['final_objective','final_failure_rate','final_skill_cost','failure_max','cumulative_violation']:
            values=[r[key] for r in chosen];row[key+'_mean']=float(np.mean(values));row[key+'_std']=float(np.std(values,ddof=1 if len(values)>1 else 0))
        row['all_nonzero_speeds_safe']=sum(r['final_all_nonzero_speeds_safe'] for r in chosen)
        aggregate.append(row)
    csv_write(out/'data/aggregate.csv',aggregate)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for j,key in enumerate(['objective','failure_rate','skill_cost']):
        for method in config['methods']:
            indices=[i for i,l in enumerate(labels) if l[1]==method];v=s[key][:,indices]
            x=np.arange(len(states))*config['observations_per_iteration']
            mean=v.mean(-1);sd=v.std(-1,ddof=1 if v.shape[-1]>1 else 0)
            axes[j].plot(x,mean,label=method);axes[j].fill_between(x,mean-sd,mean+sd,alpha=.12)
        axes[j].set_title(key+' / mean ± SD');axes[j].set_xlabel('total observations incl. skill + assessments');axes[j].grid(alpha=.2)
        if key!='objective':axes[j].axhline(.05,color='grey',linestyle=':')
    axes[0].legend();fig.tight_layout();fig.savefig(out/'figures/learning.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(5,1,figsize=(11,12),sharex=True)
    for k,method in enumerate(config['methods']):
        indices=[i for i,l in enumerate(labels) if l[1]==method]
        im=axes[k].imshow(s['conditional'][:,indices,1:].mean(1).T,origin='lower',aspect='auto',vmin=0,vmax=.3,
            extent=(0,config['updates']*config['observations_per_iteration'],.125,1.125),cmap='magma_r')
        axes[k].set_yticks(V[1:]);axes[k].set_ylabel(method+' / speed')
    axes[-1].set_xlabel('total observations');fig.colorbar(im,ax=list(axes),fraction=.025,label='mean conditional failure')
    fig.savefig(out/'figures/conditional_skill.png',dpi=140,bbox_inches='tight');plt.close(fig)
    sources=[Path(__file__).resolve(),HERE/'config.toml',ROOT/'lab/src/rl_lab/algorithms/risky_progress_skill_sampled.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_skill.py',ROOT/'lab/src/rl_lab/algorithms/risky_progress_distribution.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_natural.py',ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py',
        ROOT/'lab/src/rl_lab/envs/risky_progress.py']
    write_json(out/'data/run.json',dict(config=config,device='CPU NumPy (non-NN)',parallelism=1,calculation_seconds=elapsed,
        numpy=np.__version__,platform=platform.platform(),oracle_only_for_reporting=True,
        input_sha256={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    write_json(out/'manifest.json',dict(complete=True,sha256={str(p.relative_to(out)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ['data','figures'] for p in (out/folder).rglob('*') if p.is_file()}))


def verify(out,replay=False,seed=None):
    run_info=json.loads((out/'data/run.json').read_text());config=run_info['config'];labels=labels_for(config)
    for name,digest in run_info['input_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for name,digest in json.loads((out/'manifest.json').read_text())['sha256'].items():assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest,name
    d=np.load(out/'data/states.npz');states,skills,events,counts,failures=[d[k] for k in ['states','skills','events','counts','failures']]
    steps=config['updates'];n=len(labels)
    assert states.shape==(steps+1,n,6,5) and skills.shape==(steps,n,6,5)
    assert counts.shape==(steps,n,4,5,5) and events.shape==(steps,n,len(EVENTS))
    assert np.isfinite(states).all() and np.isfinite(events).all() and (states[...,0]==0).all()
    assert (counts.sum(axis=(-1,-2))==config['slot_size']).all() and (failures<=counts).all()
    assert (events[:,:,6]==config['observations_per_iteration']).all()
    assert (events[:,:,0]<=config['kl_ceiling']*(1+1e-9)).all()
    s,summary=summaries(config,states,events,counts,failures)
    assert all(r['observations']==steps*config['observations_per_iteration'] for r in summary)
    for i,(_,m) in enumerate(labels):
        if m=='V4':assert (counts[:,i,0,0].sum(-1)==0).all()
    replayed=0
    if replay:
        for i,(seed_value,method) in enumerate(labels):
            if seed is not None and seed_value!=seed:continue
            for t in range(steps):
                supplied=list(zip(counts[t,i],failures[t,i]))
                final,info=update(states[t,i],method,None,config,supplied=supplied)
                np.testing.assert_array_equal(final,states[t+1,i]);np.testing.assert_array_equal(info['skill'],skills[t,i])
                np.testing.assert_array_equal([info[k] for k in EVENTS],events[t,i]);replayed+=1
    with (out/'data/summary.csv').open() as file:saved=list(csv.DictReader(file))
    assert len(saved)==n
    for expected,actual in zip(summary,saved):
        for key,value in expected.items():
            if isinstance(value,(float,np.floating)):assert float(actual[key])==value,key
            else:assert actual[key]==('' if value is None else str(value)),key
    with gzip.open(out/'data/learning.csv.gz','rt') as file:
        rows=0
        for row in csv.DictReader(file):
            t,i=divmod(rows,n)
            assert int(row['step'])==t and int(row['observations'])==t*config['observations_per_iteration']
            for key in ['objective','failure_rate','skill_cost']:assert float(row[key])==s[key][t,i]
            rows+=1
    assert rows==(steps+1)*n
    return dict(complete=True,conditions=n,iterations_per_condition=steps,budget_iterations=steps*n,
        total_observations=int(counts.sum()),observations_per_condition=steps*config['observations_per_iteration'],
        saved_states=rows,transitions_replayed=replayed,replay_seed=seed,
        effective_updates=sum(r['effective_updates'] for r in summary),maximum_actual_kl=float(events[:,:,0].max()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--updates',type=int);p.add_argument('--seeds',type=int)
    p.add_argument('--verify',action='store_true');p.add_argument('--replay',action='store_true');p.add_argument('--seed',type=int)
    args=p.parse_args()
    if args.verify:print(json.dumps(verify(args.output,args.replay,args.seed)));return
    config=tomllib.loads((HERE/'config.toml').read_text())
    if args.updates:config['updates']=args.updates
    if args.seeds:config['seeds']=list(range(args.seeds))
    assert config['observations_per_iteration']==config['slot_size']*4
    if (args.output/'data').exists():raise FileExistsError('Use fresh output; preserve prior evidence')
    (args.output/'data').mkdir(parents=True);(args.output/'figures').mkdir()
    start=time.perf_counter();states,skills,events,counts,failures=run(config);elapsed=time.perf_counter()-start
    export(args.output,config,states,skills,events,counts,failures,elapsed)
    result=verify(args.output,args.replay)
    write_json(args.output/'verification.json',result)
    print(json.dumps({**result,'calculation_seconds':elapsed,'total_seconds':time.perf_counter()-start}))


if __name__=='__main__':main()
