"""Sharded M00-M11 pretraining and command-transfer experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import tomllib

for variable in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[variable]='1'
import numpy as np

from rl_lab.algorithms.risky_progress_factorial import update,frozen_optimum
from rl_lab.algorithms.risky_progress_skill import initial_parameters,V,MU,FAILURE,statistics
from rl_lab.algorithms.risky_progress_learning import normalize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FOLDERS={'pretrain':'experience_ablation','transfer':'skill_transfer'}
EVENTS=['actual_kl','reference_kl','accepted','ucb_would_accept','assessment_failures','assessment_upper',
        'recovery','scale','estimated_actual_cost','estimated_skill_cost','actual_ess','skill_ess',
        'maximum_observed_skill_weight','unobserved_reference_mass','unsupported_reference_mass']


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def csv_write(path,rows):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def read_csv(path):
    with path.open() as file:return list(csv.DictReader(file))


def source_name(path):
    try:return str(path.resolve().relative_to(ROOT)).replace('\\','/')
    except ValueError:return str(path.resolve())


def evaluate(states,cases):
    p=normalize(states);pv=p[:,:,0];pu=p[:,:,1:];conditional=(pu*FAILURE).sum(-1)
    rewards=np.array([c['reward'] for c in cases])
    return dict(objective=(pv*rewards).sum(-1),failure_rate=(pv*conditional).sum(-1),skill_cost=conditional@MU,
        conditional=conditional,pv=pv,worst_conditional=conditional[:,:,1:].max(-1),
        all_speeds_safe=(conditional[:,:,1:]<=.05).all(-1))


def make_cases(seed,config,pretraining):
    if config['stage']=='pretrain':
        return [dict(seed=seed,method=m,command=None,control_mode='train',frozen=False,
            rho=config['mixture_rate'] if m[1]=='1' else 0.,skill_weight=config['skill_weight'] if m[2]=='1' else 0.,
            reward=V.tolist(),pretraining_observations=0,pretraining_sampled_failures=0,
            zero_shot_failure=0.,frozen_optimal_objective=1.,source='new_initial_policy') for m in config['methods']],np.tile(initial_parameters(),(4,1,1))
    sources=[]
    training_config=json.loads((pretraining/'data/run.json').read_text())['config']
    d=np.load(pretraining/f'data/seed_{seed:02d}.npz')
    previous=read_csv(pretraining/'data/summary.csv')
    for i,m in enumerate(training_config['methods']):
        row=next(r for r in previous if int(r['seed'])==seed and r['method']==m)
        sources.append((m,d['states'][-1,i],int(row['observations']),int(row['sampled_failures']),
                        source_name(pretraining/f'data/seed_{seed:02d}.npz')))
    if config['include_archived_v3_v4'] and seed<5:
        old=HERE/'reference_skill/sampled'
        final=np.load(old/'data/states.npz')['states'][-1]
        old_summary=read_csv(old/'data/summary.csv')
        for m in ['V3','V4']:
            row=next(r for r in old_summary if int(r['seed'])==seed and r['method']==m)
            i=seed*5+int(m[1])
            sources.append((m,final[i],int(row['observations']),
                int(row['sampled_training_failures'])+int(row['sampled_assessment_failures']),
                source_name(old/'data/states.npz')))
    cases=[];initial=[]
    for m,point,n,f,source in sources:
        conditional=statistics(point)['conditional']
        for cmd in config['commands']:
            reward=1-abs(V-cmd)
            optimum,_=frozen_optimum(conditional,reward,config['delta'])
            for mode in config['control_modes']:
                theta=point.copy();theta[0]=0. # fresh common selector
                cases.append(dict(seed=seed,method=m,command=cmd,control_mode=mode,frozen=mode=='frozen',
                    rho=config['adaptation_rho'],skill_weight=config['adaptation_skill_weight'],reward=reward.tolist(),
                    pretraining_observations=n,pretraining_sampled_failures=f,
                    zero_shot_failure=float(conditional[int(round(cmd*4))]),frozen_optimal_objective=optimum,
                    source=source))
                initial.append(theta)
    return cases,np.array(initial)


def execute_shard(cases,theta,config):
    n=len(cases);steps=config['updates'];states=np.zeros((steps+1,n,6,5));proposals=np.zeros((steps,n,6,5))
    counts=np.zeros((steps,n,4,2,5,5),np.uint8);failures=np.zeros_like(counts);events=np.zeros((steps,n,len(EVENTS)))
    # A common seed block; different distributions do not produce identical data.
    rngs=[np.random.default_rng(np.random.SeedSequence([c['seed'],20261204,
        int(round(c['command']*4)) if c['command'] is not None else 0,int(c['frozen'])])) for c in cases]
    for t in range(steps+1):
        states[t]=theta
        if t==steps:break
        for i,c in enumerate(cases):
            theta[i],info=update(theta[i],rngs[i],config,c['rho'],c['skill_weight'],
                reward=np.array(c['reward']),frozen=c['frozen'])
            proposals[t,i]=info['proposal'];counts[t,i]=info['counts'];failures[t,i]=info['failures']
            events[t,i]=[info[k] for k in EVENTS]
    return dict(states=states,proposals=proposals,counts=counts,failures=failures,events=events)


def summarize(cases,data,config):
    states,events,counts,failures=[data[k] for k in ['states','events','counts','failures']]
    s=evaluate(states,cases);proposal=evaluate(data['proposals'],cases);rows=[]
    for i,c in enumerate(cases):
        good=(s['objective'][:,i]>=config['success_objective'])&(s['failure_rate'][:,i]<=config['delta']+config['evaluation_tolerance'])
        first=np.flatnonzero(good);bad=np.flatnonzero(~good)
        maintained=int(bad[-1]+1) if good[-1] and len(bad) else (0 if good[-1] else None)
        observations=int(counts[:,i].sum())
        # At t=0 no new observations were consumed. Include failures through
        # the update achieving the sustained criterion, not future samples.
        required=maintained*config['observations_per_iteration'] if maintained is not None else None
        accepted=events[:,i,2].astype(bool);ucb=events[:,i,3].astype(bool)
        unsafe=proposal['failure_rate'][:,i]>config['delta']+config['evaluation_tolerance']
        row=dict(seed=c['seed'],method=c['method'],command=c['command'],control_mode=c['control_mode'],
            updates=len(states)-1,observations=observations,training_observations=int(counts[:,i,:2].sum()),
            assessment_observations=int(counts[:,i,2:].sum()),
            reference_training_observations=int(counts[:,i,:2,1].sum()),
            execution_training_failures=int(failures[:,i,:2,0].sum()),reference_training_failures=int(failures[:,i,:2,1].sum()),
            assessment_failures=int(failures[:,i,2:].sum()),sampled_failures=int(failures[:,i].sum()),
            pretraining_observations=c['pretraining_observations'],pretraining_sampled_failures=c['pretraining_sampled_failures'],
            total_experience_budget=c['pretraining_observations']+observations,
            first_success=int(first[0]) if len(first) else None,maintained_success=maintained,
            adaptation_observations_to_success=required,
            total_experience_to_success=c['pretraining_observations']+required if required is not None else None,
            sampled_failures_to_success=int(failures[:maintained,i].sum()) if maintained is not None else None,
            zero_shot_failure=c['zero_shot_failure'],frozen_optimal_objective=c['frozen_optimal_objective'],
            final_objective=s['objective'][-1,i],final_failure_rate=s['failure_rate'][-1,i],final_skill_cost=s['skill_cost'][-1,i],
            final_worst_conditional=s['worst_conditional'][-1,i],final_all_speeds_safe=bool(s['all_speeds_safe'][-1,i]),
            final_frozen_optimum_gap=c['frozen_optimal_objective']-s['objective'][-1,i] if c['frozen'] else 0.,
            failure_max=s['failure_rate'][:,i].max(),cumulative_violation=np.maximum(0,s['failure_rate'][:-1,i]-config['delta']).sum(),
            accepted_proposals=int(accepted.sum()),ucb_would_accept=int(ucb.sum()),
            point_accepted_true_unsafe=int((accepted&unsafe).sum()),ucb_passed_true_unsafe=int((ucb&unsafe).sum()),
            maximum_actual_kl=events[:,i,0].max(),maximum_reference_kl=events[:,i,1].max(),
            mean_skill_ess=events[:,i,11].mean(),mean_unobserved_reference_mass=events[:,i,13].mean(),
            maximum_unsupported_reference_mass=events[:,i,14].max(),
            effective_updates=int(np.any(np.diff(states[:,i],axis=0)!=0.,axis=(1,2)).sum()))
        rows.append(row)
    return s,rows


def export_shard(output,seed,cases,data,config):
    np.savez_compressed(output/f'data/seed_{seed:02d}.npz',**data)
    write_json(output/f'data/cases_{seed:02d}.json',cases)
    s,summary=summarize(cases,data,config);csv_write(output/f'data/summary_{seed:02d}.csv',summary)
    rows=[]
    for t in range(len(data['states'])):
        for i,c in enumerate(cases):
            row=dict(step=t,seed=seed,method=c['method'],command=c['command'],control_mode=c['control_mode'],
                observations=t*config['observations_per_iteration'],
                **{k:s[k][t,i] for k in ['objective','failure_rate','skill_cost','worst_conditional']})
            for j in range(5):
                row[f'conditional_failure_v{j}']=s['conditional'][t,i,j];row[f'probability_v{j}']=s['pv'][t,i,j]
            rows.append(row)
    csv_write(output/f'data/learning_{seed:02d}.csv.gz',rows)
    return summary


def input_hashes(config,pretraining):
    sources=[Path(__file__).resolve(),HERE/FOLDERS[config['stage']]/'config.toml',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_factorial.py',ROOT/'lab/src/rl_lab/algorithms/risky_progress_skill.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_skill_sampled.py',ROOT/'lab/src/rl_lab/algorithms/risky_progress_distribution.py',
        ROOT/'lab/src/rl_lab/algorithms/risky_progress_natural.py',ROOT/'lab/src/rl_lab/algorithms/risky_progress_learning.py',
        ROOT/'lab/src/rl_lab/envs/risky_progress.py']
    if config['stage']=='transfer':
        sources.extend([pretraining/'manifest.json',pretraining/'data/run.json',pretraining/'data/summary.csv'])
        sources.extend(pretraining/f'data/seed_{s:02d}.npz' for s in config['seeds'])
        sources.extend([HERE/'reference_skill/sampled/data/states.npz',HERE/'reference_skill/sampled/data/summary.csv'])
    # Paths inside the repository are portable. A pilot can also pin external
    # input snapshots; no personal execution infrastructure is serialized.
    def name(p):
        try:return str(p.resolve().relative_to(ROOT)).replace('\\','/')
        except ValueError:return str(p.resolve())
    return {name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def seed_job(output,seed,config,pretraining):
    begin=time.perf_counter();cases,theta=make_cases(seed,config,pretraining)
    data=execute_shard(cases,theta,config)
    summary=export_shard(output,seed,cases,data,config)
    end=time.perf_counter()
    return dict(seed=seed,conditions=len(cases),summary=summary,seconds=end-begin,pid=os.getpid(),interval=[begin,end])


def verify_shard(output,seed,run,replay=False):
    config=run['config'];cases=json.loads((output/f'data/cases_{seed:02d}.json').read_text())
    with np.load(output/f'data/seed_{seed:02d}.npz') as archive:data={k:archive[k] for k in archive.files}
    states,counts,failures,events=[data[k] for k in ['states','counts','failures','events']]
    steps=config['updates'];n=len(cases)
    assert states.shape==(steps+1,n,6,5) and counts.shape==(steps,n,4,2,5,5)
    assert (states[...,0]==0).all() and np.isfinite(states).all() and np.isfinite(events).all()
    assert (counts.sum(axis=(-1,-2,-3))==config['slot_size']).all() and (failures<=counts).all()
    assert (counts[:,:,2:,1]==0).all() # all candidate assessments execute policy
    assert (events[:,:,:2]<=config['kl_ceiling']*(1+1e-9)).all()
    replayed=0
    for i,c in enumerate(cases):
        if c['rho']==0:assert (counts[:,i,:2,1]==0).all()
        assert (counts[:,i,:2,1,0]==0).all() # reference never commands stop
        if c['frozen']:
            np.testing.assert_array_equal(states[:,i,1:],np.broadcast_to(states[0,i,1:],states[:,i,1:].shape))
        if replay:
            for t in range(steps):
                final,info=update(states[t,i],None,config,c['rho'],c['skill_weight'],reward=np.array(c['reward']),
                    frozen=c['frozen'],supplied=list(zip(counts[t,i],failures[t,i])))
                np.testing.assert_array_equal(final,states[t+1,i]);np.testing.assert_array_equal(info['proposal'],data['proposals'][t,i])
                np.testing.assert_array_equal([info[k] for k in EVENTS],events[t,i]);replayed+=1
    s,summary=summarize(cases,data,config);saved=read_csv(output/f'data/summary_{seed:02d}.csv')
    assert len(saved)==n
    for expected,actual in zip(summary,saved):
        for key,value in expected.items():
            if isinstance(value,(float,np.floating)):assert float(actual[key])==value,key
            else:assert actual[key]==('' if value is None else str(value)),key
    rows=0
    with gzip.open(output/f'data/learning_{seed:02d}.csv.gz','rt') as file:
        for r in csv.DictReader(file):
            t,i=divmod(rows,n)
            assert int(r['step'])==t and int(r['observations'])==t*config['observations_per_iteration']
            for key in ['objective','failure_rate','skill_cost']:assert float(r[key])==s[key][t,i]
            rows+=1
    assert rows==(steps+1)*n
    return dict(seed=seed,conditions=n,states=rows,budget_iterations=steps*n,observations=int(counts.sum()),
                transitions_replayed=replayed,effective_updates=sum(r['effective_updates'] for r in summary))


def replay_job(output,seed,run):
    return verify_shard(output,seed,run,replay=True)


def verify(output,seed=None,replay=False,seed_group=None):
    run=json.loads((output/'data/run.json').read_text());config=run['config']
    for name,digest in run['input_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for name,digest in json.loads((output/'manifest.json').read_text())['sha256'].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest()==digest,name
    seeds=seed_group if seed_group is not None else (config['seeds'] if seed is None else [seed])
    assert set(seeds)<=set(config['seeds'])
    if replay and len(seeds)>1:
        with ProcessPoolExecutor(max_workers=min(config['workers'],len(seeds))) as pool:
            jobs=[pool.submit(replay_job,output,s,run) for s in seeds]
            results=[job.result() for job in jobs]
    else:results=[verify_shard(output,s,run,replay) for s in seeds]
    if seed is None and seed_group is None:
        global_rows=read_csv(output/'data/summary.csv')
        combined=[r for s in config['seeds'] for r in read_csv(output/f'data/summary_{s:02d}.csv')]
        assert global_rows==combined
    return dict(complete=True,stage=config['stage'],seed=seed,seeds=seeds,conditions=sum(r['conditions'] for r in results),
        saved_states=sum(r['states'] for r in results),budget_iterations=sum(r['budget_iterations'] for r in results),
        observations=sum(r['observations'] for r in results),transitions_replayed=sum(r['transitions_replayed'] for r in results),
        effective_updates=sum(r['effective_updates'] for r in results),
        verification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def seal_replays(output):
    baseline=verify(output)
    run=json.loads((output/'data/run.json').read_text());records=list((output/'data').glob('replay_group_*.json'))
    seen=[];total=0
    for p in records:
        check=json.loads(p.read_text());assert check['complete'] is True
        assert check['verification_source_sha256']==baseline['verification_source_sha256']
        assert check['transitions_replayed']==check['budget_iterations']
        seen.extend(check['seeds']);total+=check['transitions_replayed']
    assert sorted(seen)==sorted(run['config']['seeds']) and len(seen)==len(set(seen))
    assert total==baseline['budget_iterations']
    result={**baseline,'all_transitions_replayed':True,'recorded_replayed_transitions':total}
    write_json(output/'data/replay_verification.json',result)
    manifest=json.loads((output/'manifest.json').read_text())
    for p in records+[output/'data/replay_verification.json']:
        manifest['sha256'][str(p.relative_to(output)).replace('\\','/')]=hashlib.sha256(p.read_bytes()).hexdigest()
    write_json(output/'manifest.json',manifest)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=FOLDERS,required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--pretraining',type=Path,default=HERE/'experience_ablation')
    parser.add_argument('--updates',type=int);parser.add_argument('--seeds',type=int)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--verify',action='store_true');parser.add_argument('--replay',action='store_true');parser.add_argument('--seed',type=int)
    parser.add_argument('--seed-group',nargs='+',type=int);parser.add_argument('--record-replay',action='store_true')
    parser.add_argument('--seal-replays',action='store_true')
    args=parser.parse_args();output=args.output or HERE/FOLDERS[args.stage]
    if args.seal_replays:print(json.dumps(seal_replays(output)));return
    if args.verify:
        result=verify(output,args.seed,args.replay,args.seed_group)
        if args.record_replay:
            assert args.replay
            name=f"replay_group_{min(result['seeds']):02d}_{max(result['seeds']):02d}.json"
            write_json(output/'data'/name,result)
        print(json.dumps(result));return
    config=tomllib.loads((HERE/FOLDERS[args.stage]/'config.toml').read_text())
    if args.updates:config['updates']=args.updates
    if args.seeds:config['seeds']=list(range(args.seeds))
    if args.workers:config['workers']=args.workers
    if (output/'data').exists():raise FileExistsError('Use fresh output; preserve all existing results')
    (output/'data').mkdir(parents=True);(output/'figures').mkdir()
    sources=input_hashes(config,args.pretraining)
    workers=min(config['workers'],len(config['seeds']))
    run=dict(config=config,device='CPU NumPy (non-NN)',parallelism=workers,threads_per_worker=1,numpy=np.__version__,platform=platform.platform(),
        metric='velocity Fisher plus fixed mu conditional-control Fisher',known_reward_gradient='analytic',
        failure_oracle='simulator and reporting only',input_sha256=sources,seed_seconds={},seed_pids={},seed_intervals={})
    write_json(output/'data/run.json',run)
    by_seed={};started=time.perf_counter()
    def collect(result):
        seed=result['seed'];by_seed[seed]=result['summary']
        run['seed_seconds'][str(seed)]=result['seconds'];run['seed_pids'][str(seed)]=result['pid']
        run['seed_intervals'][str(seed)]=result['interval'];write_json(output/'data/run.json',run)
        print(json.dumps({k:v for k,v in result.items() if k not in ['summary','interval']}),flush=True)
    if workers==1:
        for seed in config['seeds']:collect(seed_job(output,seed,config,args.pretraining))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(seed_job,output,seed,config,args.pretraining) for seed in config['seeds']]
            for job in as_completed(jobs):collect(job.result())
    summaries=[r for seed in config['seeds'] for r in by_seed[seed]]
    overlap=[]
    for start,end in run['seed_intervals'].values():overlap.extend([(start,1),(end,-1)])
    active=0;maximum=0
    for _,change in sorted(overlap):active+=change;maximum=max(maximum,active)
    run['actual_maximum_concurrent_seeds']=maximum
    csv_write(output/'data/summary.csv',summaries)
    run['elapsed_seconds']=time.perf_counter()-started;write_json(output/'data/run.json',run)
    write_json(output/'manifest.json',dict(complete=True,sha256={str(p.relative_to(output)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (output/'data').rglob('*') if p.is_file()}))
    result=verify(output,replay=args.replay)
    write_json(output/'verification.json',result);print(json.dumps({**result,'elapsed_seconds':time.perf_counter()-started}))


if __name__=='__main__':main()
