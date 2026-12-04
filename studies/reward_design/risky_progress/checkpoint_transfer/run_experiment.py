"""Reuse archived intermediate policies; never repeat Progress pretraining."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import tomllib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run_skill_factorial import ROOT,execute_shard,export_shard,verify,write_json,csv_write,seal_replays,source_name
import numpy as np
from rl_lab.algorithms.risky_progress_skill import statistics,V
from rl_lab.algorithms.risky_progress_factorial import frozen_optimum


def inputs(config):
    base=HERE.parent;previous=base/'experience_ablation'
    files=[Path(__file__),HERE/'config.toml',base/'run_skill_factorial.py',previous/'manifest.json',previous/'data/run.json']
    files.extend(previous/f'data/seed_{s:02d}.npz' for s in config['seeds'])
    files.extend(ROOT/'lab/src/rl_lab/algorithms'/n for n in ['risky_progress_factorial.py','risky_progress_skill.py',
        'risky_progress_skill_sampled.py','risky_progress_learning.py','risky_progress_distribution.py','risky_progress_natural.py'])
    files.append(ROOT/'lab/src/rl_lab/envs/risky_progress.py')
    return {source_name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def seed_job(output,seed,config):
    start=time.perf_counter();cases=[];initial=[]
    source=HERE.parent/f'experience_ablation/data/seed_{seed:02d}.npz'
    old=np.load(source)
    for step in config['checkpoints']:
        for m,index in [('M00',0),('M11',3)]:
            point=old['states'][step,index];conditional=statistics(point)['conditional']
            for command in config['commands']:
                reward=1-abs(V-command);optimum,_=frozen_optimum(conditional,reward)
                for mode in config['control_modes']:
                    cases.append(dict(seed=seed,method=f'{m}@{step}',command=command,control_mode=mode,
                        checkpoint_step=step,frozen=mode=='frozen',rho=0.,skill_weight=0.,reward=reward.tolist(),
                        pretraining_observations=step*256,pretraining_sampled_failures=int(old['failures'][:step,index].sum()),
                        zero_shot_failure=float(conditional[int(round(command*4))]),frozen_optimal_objective=optimum,
                        source=source_name(source)))
                    theta=point.copy();theta[0]=0.;initial.append(theta)
    data=execute_shard(cases,np.array(initial),config);summary=export_shard(output,seed,cases,data,config)
    end=time.perf_counter()
    return dict(seed=seed,summary=summary,pid=os.getpid(),seconds=end-start,interval=[start,end])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--updates',type=int);p.add_argument('--seeds',type=int);p.add_argument('--workers',type=int)
    p.add_argument('--checkpoints',type=int,nargs='+');p.add_argument('--verify',action='store_true');p.add_argument('--replay',action='store_true')
    p.add_argument('--seed-group',type=int,nargs='+');p.add_argument('--record-replay',action='store_true');p.add_argument('--seal-replays',action='store_true')
    a=p.parse_args()
    if a.seal_replays:print(json.dumps(seal_replays(a.output)));return
    if a.verify:
        result=verify(a.output,replay=a.replay,seed_group=a.seed_group)
        if a.record_replay:
            assert a.replay;write_json(a.output/f"data/replay_group_{min(result['seeds']):02d}_{max(result['seeds']):02d}.json",result)
        print(json.dumps(result));return
    config=tomllib.loads((HERE/'config.toml').read_text())
    for key in ['updates','workers','checkpoints']:
        if getattr(a,key) is not None:config[key]=getattr(a,key)
    if a.seeds:config['seeds']=list(range(a.seeds))
    if (a.output/'data').exists():raise FileExistsError('Preserve existing data; choose fresh output')
    (a.output/'data').mkdir(parents=True);(a.output/'figures').mkdir(exist_ok=True)
    start=time.perf_counter();workers=min(config['workers'],len(config['seeds']))
    run=dict(config=config,device='CPU NumPy (non-NN)',parallelism=workers,threads_per_worker=1,
        numpy=np.__version__,input_sha256=inputs(config),seed_pids={},seed_intervals={},seed_seconds={})
    write_json(a.output/'data/run.json',run);summary={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(seed_job,a.output,seed,config) for seed in config['seeds']]
        for task in as_completed(tasks):
            r=task.result();s=r['seed'];summary[s]=r['summary'];run['seed_pids'][str(s)]=r['pid']
            run['seed_intervals'][str(s)]=r['interval'];run['seed_seconds'][str(s)]=r['seconds']
            write_json(a.output/'data/run.json',run);print(json.dumps({k:v for k,v in r.items() if k not in ['summary','interval']}),flush=True)
    csv_write(a.output/'data/summary.csv',[r for s in config['seeds'] for r in summary[s]])
    active=maximum=0
    for _,change in sorted(e for v in run['seed_intervals'].values() for e in [(v[0],1),(v[1],-1)]):
        active+=change;maximum=max(maximum,active)
    run['actual_maximum_concurrent_seeds']=maximum;run['elapsed_seconds']=time.perf_counter()-start
    write_json(a.output/'data/run.json',run)
    write_json(a.output/'manifest.json',dict(complete=True,sha256={str(f.relative_to(a.output)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (a.output/'data').rglob('*') if f.is_file()}))
    result=verify(a.output,replay=a.replay);write_json(a.output/'verification.json',result);print(json.dumps(result))


if __name__=='__main__':main()
