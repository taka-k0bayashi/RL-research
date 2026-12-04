"""No-pretraining control using the unchanged common adaptation implementation."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from run_skill_factorial import ROOT,execute_shard,export_shard,verify,write_json,csv_write,seal_replays,source_name
import numpy as np
from rl_lab.algorithms.risky_progress_skill import initial_parameters,statistics,V
from rl_lab.algorithms.risky_progress_factorial import frozen_optimum

HERE=Path(__file__).resolve().parent


def seed_job(out,seed,config):
    start=time.perf_counter();cases=[];initial=[]
    point=initial_parameters();point[0]=0.;conditional=statistics(point)['conditional']
    for command in config['commands']:
        reward=1-abs(V-command);optimum,_=frozen_optimum(conditional,reward)
        for mode in config['control_modes']:
            cases.append(dict(seed=seed,method='scratch',command=command,control_mode=mode,frozen=mode=='frozen',
                rho=0.,skill_weight=0.,reward=reward.tolist(),pretraining_observations=0,pretraining_sampled_failures=0,
                zero_shot_failure=float(conditional[int(round(command*4))]),frozen_optimal_objective=optimum,
                source='untrained BASE controls; no source checkpoint'))
            initial.append(point.copy())
    data=execute_shard(cases,np.array(initial),config)
    summary=export_shard(out,seed,cases,data,config);end=time.perf_counter()
    return dict(seed=seed,summary=summary,pid=os.getpid(),seconds=end-start,interval=[start,end])


def input_hashes():
    base=ROOT/'studies/reward_design/risky_progress'
    files=[Path(__file__).resolve(),HERE/'config.toml',base/'run_skill_factorial.py']
    files.extend(ROOT/'lab/src/rl_lab/algorithms'/name for name in ['risky_progress_factorial.py','risky_progress_skill.py',
        'risky_progress_skill_sampled.py','risky_progress_distribution.py','risky_progress_natural.py','risky_progress_learning.py'])
    files.append(ROOT/'lab/src/rl_lab/envs/risky_progress.py')
    return {source_name(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--updates',type=int);p.add_argument('--seeds',type=int);p.add_argument('--workers',type=int)
    p.add_argument('--verify',action='store_true');p.add_argument('--replay',action='store_true');p.add_argument('--seed-group',type=int,nargs='+')
    p.add_argument('--record-replay',action='store_true');p.add_argument('--seal-replays',action='store_true');a=p.parse_args()
    if a.seal_replays:print(json.dumps(seal_replays(a.output)));return
    if a.verify:
        result=verify(a.output,replay=a.replay,seed_group=a.seed_group)
        if a.record_replay:
            assert a.replay
            write_json(a.output/f"data/replay_group_{min(result['seeds']):02d}_{max(result['seeds']):02d}.json",result)
        print(json.dumps(result));return
    config=tomllib.loads((HERE/'config.toml').read_text())
    if a.updates:config['updates']=a.updates
    if a.seeds:config['seeds']=list(range(a.seeds))
    if a.workers:config['workers']=a.workers
    if (a.output/'data').exists():raise FileExistsError('Use fresh output; preserve prior results')
    (a.output/'data').mkdir(parents=True);(a.output/'figures').mkdir()
    workers=min(config['workers'],len(config['seeds']));start=time.perf_counter()
    run=dict(config=config,device='CPU NumPy (non-NN)',parallelism=workers,threads_per_worker=1,numpy=np.__version__,
        platform=platform.platform(),input_sha256=input_hashes(),seed_pids={},seed_intervals={},seed_seconds={})
    write_json(a.output/'data/run.json',run);summary={}
    def collect(r):
        s=r['seed'];summary[s]=r['summary'];run['seed_pids'][str(s)]=r['pid'];run['seed_intervals'][str(s)]=r['interval']
        run['seed_seconds'][str(s)]=r['seconds'];write_json(a.output/'data/run.json',run)
        print(json.dumps({k:v for k,v in r.items() if k not in ['summary','interval']}),flush=True)
    if workers==1:
        for seed in config['seeds']:collect(seed_job(a.output,seed,config))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(seed_job,a.output,seed,config) for seed in config['seeds']]
            for j in as_completed(jobs):collect(j.result())
    csv_write(a.output/'data/summary.csv',[r for s in config['seeds'] for r in summary[s]])
    active=0;maximum=0
    changes=[event for interval in run['seed_intervals'].values() for event in [(interval[0],1),(interval[1],-1)]]
    for _,change in sorted(changes):active+=change;maximum=max(maximum,active)
    run['actual_maximum_concurrent_seeds']=maximum;run['elapsed_seconds']=time.perf_counter()-start;write_json(a.output/'data/run.json',run)
    write_json(a.output/'manifest.json',dict(complete=True,sha256={str(f.relative_to(a.output)).replace('\\','/'):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (a.output/'data').rglob('*') if f.is_file()}))
    result=verify(a.output,replay=a.replay);write_json(a.output/'verification.json',result)
    print(json.dumps({**result,'elapsed_seconds':time.perf_counter()-start}))


if __name__=='__main__':main()
