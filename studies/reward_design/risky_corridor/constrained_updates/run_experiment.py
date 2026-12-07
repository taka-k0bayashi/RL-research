"""E1 constrained-update comparison and existing-policy steering probes."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import tomllib
import numpy as np
import torch
from studies.reward_design.risky_corridor.constrained_updates import learner as learn
from studies.reward_design.risky_corridor.constrained_updates.evaluation import evaluate
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load
from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write,seed_training_rng

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
METHODS=['A0','A1','A2','A3','A4','A5']


def inputs():
    paths=[*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_constrained_updates.py']
    for name in ['e1_baselines','bootstrap_audit','failure_estimation','signal_ablation','learning_diagnostics']:
        paths+=list((HERE.parent/name).glob('*.py'))
    paths += [ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def controls():
    records=json.loads((ROOT/'runs/corridor-e1-baselines/conditional/conditions.json').read_text())
    for r in records:
        if r['method'] in ['U','P'] and r['penalty']==20.:
            yield dict(r,method='A0' if r['method']=='U' else 'A2',original_method=r['method'])


def checkpoint_path(record,step=120):
    return ROOT/record['source_directory']/f"checkpoints/{record['source_method']}-seed{record['seed']}-step{step}.npz"


def historic_failures(record):
    path=ROOT/record['source_directory']/f"diagnostics-{record['source_method']}-seed{record['seed']}.csv"
    with path.open() as f:records=list(csv.DictReader(f))
    return sum(int(float(r['failures'])) for r in records)


def saved_policies():
    old=ROOT/'runs/corridor-bootstrap-audit/aligned/train/conditions.json'
    for r in json.loads(old.read_text()):
        if r['arm']=='E1' and r['method'] in ['R0','C5']:
            yield dict(r,method='M5' if r['method']=='C5' else 'R0',penalty=20. if r['method']=='C5' else 0.)
    for r in json.loads((ROOT/'runs/corridor-e1-baselines/conditional/conditions.json').read_text()):
        yield r


def train(output,cfg,pilot=False):
    records=[]
    reuse_a1=not pilot and cfg['constraint']<.05
    specs=[(m,s) for s in cfg['seeds'] for m in METHODS if pilot or (m not in ['A0','A2'] and not(reuse_a1 and m=='A1'))]
    if not pilot:
        for r in controls():
            policy=learn.Policy().cuda();path=checkpoint_path(r);load(policy,path)
            ev=[]
            for noise in [0.,1.]:
                v,_=evaluate(policy,cfg['evaluation_environments'],r['seed']+10000,.8,noise)
                ev.append(dict(method=r['method'],seed=r['seed'],step=120,noise=noise,**v))
            tag=f"{r['method']}-seed{r['seed']}"
            table(output/f'evaluation-{tag}.csv',ev)
            records.append(dict(method=r['method'],seed=r['seed'],reused=True,constraint=cfg['constraint'],
                checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),
                original_record=r,evaluation_file=f'evaluation-{tag}.csv',updates=120,device='cuda:0',
                main_executed_steps=r['executed_steps'],main_allocated_steps=r['allocated_steps'],
                main_failures=historic_failures(r),
                candidate_episodes=0,candidate_executed_steps=0,candidate_failures=0,seconds=0.))
        if reuse_a1:
            import shutil
            source=output.parent/'train5'
            for rec in json.loads((source/'conditions.json').read_text()):
                if rec['method']!='A1':continue
                r=dict(rec,reused=True,constraint=cfg['constraint'])
                r['original_record']=rec
                shutil.copy2(source/r['evaluation_file'],output/r['evaluation_file'])
                records.append(r)
    write(output/'conditions.json',records)
    for method,seed in specs:
        start=time.perf_counter();torch.manual_seed(seed);policy=learn.Policy().cuda()
        actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam(policy.critic.parameters(),lr=cfg['learning_rate'])
        env=DisturbedCorridor(cfg['environments'],'cuda:0',seed+1000,.8)
        seed_training_rng(policy,seed,cfg['training_rng_evaluation_count'])
        state={};stats=[];ev=[];vectors=[];candidate_vectors=[];raw_gradients=[];steps=0
        tag=f'{method}-seed{seed}';initial=learn.flatten(learn.actor_parameters(policy)).clone()
        write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
            cuda_allocated_bytes=torch.cuda.memory_allocated(),parallel_environments=env.count))
        def checkpoint(step):
            path=output/f'checkpoints/{tag}-step{step}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        def assess(step):
            for noise in [0.,1.]:
                v,_=evaluate(policy,cfg['evaluation_environments'],seed+10000,.8,noise)
                ev.append(dict(method=method,seed=seed,step=step,noise=noise,**v))
        checkpoint(0);assess(0)
        for step in range(1,cfg['updates']+1):
            data=learn.collect(policy,env)
            info,delta,grad,proposals=learn.update(policy,actor,critic,data,method,cfg,state,
                                                70000000+seed*1000000+step*1000)
            steps+=int(data['active'].sum())
            stats.append(dict(method=method,seed=seed,step=step,main_steps=int(data['active'].sum()),
                main_failures=int(data['reward'][:,:,2].sum()),**info))
            vectors.append(delta.cpu().numpy());raw_gradients.append(grad.cpu().numpy());candidate_vectors.append(proposals.cpu().numpy())
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:checkpoint(step);assess(step)
        table(output/f'diagnostics-{tag}.csv',stats);table(output/f'evaluation-{tag}.csv',ev)
        np.savez_compressed(output/f'vectors-{tag}.npz',deltas=np.stack(vectors),gradients=np.stack(raw_gradients),proposals=np.stack(candidate_vectors))
        path=output/f'checkpoints/{tag}-step{cfg["updates"]}.npz'
        record=dict(method=method,seed=seed,reused=False,constraint=cfg['constraint'],updates=cfg['updates'],device='cuda:0',
            checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),evaluation_file=f'evaluation-{tag}.csv',
            main_executed_steps=steps,main_allocated_steps=cfg['updates']*env.count*128,
            main_failures=sum(r['main_failures'] for r in stats),
            candidate_episodes=sum(r['candidate_episodes'] for r in stats),
            candidate_executed_steps=sum(r['candidate_executed_steps'] for r in stats),
            candidate_failures=sum(r['candidate_failures'] for r in stats),
            actor_change_l2=float((learn.flatten(learn.actor_parameters(policy))-initial).norm()),seconds=time.perf_counter()-start)
        records.append(record);write(output/'conditions.json',records);print(json.dumps(record),flush=True)


def probes(output,cfg,pilot=False):
    rows=[];course_rows=[];identities=[]
    policies=list(saved_policies())
    if pilot:policies=policies[:1]
    for record in policies:
        path=checkpoint_path(record);policy=learn.Policy().cuda();load(policy,path)
        identity=dict(method=record['method'],seed=record['seed'],penalty=record['penalty'])
        identities.append(dict(**identity,checkpoint=path.relative_to(ROOT).as_posix(),sha256=sha(path)))
        for speed in cfg['probe_speeds']:
            for noise in [0.,1.]:
                value,courses=evaluate(policy,cfg['probe_episodes'],record['seed']+40000,.8,noise,fixed_speed=speed)
                rows.append(dict(**identity,body_speed=speed,noise=noise,**value))
                course_rows.extend(dict(**identity,body_speed=speed,noise=noise,**c) for c in courses)
        table(output/'probes.csv',rows);table(output/'probe_courses.csv',course_rows)
        write(output/'checkpoint_inputs.json',identities)
        print(json.dumps(dict(stage='probe',**identity)),flush=True)


def feasibility(output,cfg):
    rows=[]
    for seed in cfg['seeds']:
        for speed in [2.,3.,4.,4.5]:
            result,_=evaluate(None,cfg['evaluation_environments'],seed+400000,.8,controller_speed=speed)
            rows.append(dict(seed=seed,controller_speed=speed,**result))
    table(output/'feasibility.csv',rows)
    allowed={str(limit):any(all(r['progress']>=35 and r['failure']<=limit for r in rows if r['controller_speed']==speed)
                            for speed in [2.,3.,4.,4.5]) for limit in [.05,.03,.02]}
    write(output/'feasibility.json',dict(allowed=allowed,episodes=cfg['evaluation_environments'],seeds=cfg['seeds']))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['pilot','train','probes','feasibility'],required=True)
    p.add_argument('--constraint',type=float,default=.05);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required, no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    cfg=tomllib.loads((HERE/'config.toml').read_text());cfg['constraint']=a.constraint
    if a.mode=='pilot':cfg.update(seeds=[0],updates=2,evaluation_environments=1000,candidate_episodes=1000,probe_episodes=100)
    started=time.perf_counter()
    run=dict(config=cfg,mode=a.mode,inputs=inputs(),actual_device='cuda:0',device_name=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,python_version=sys.version)
    write(a.output/'run.json',run)
    if a.mode in ['train','pilot']:train(a.output,cfg,a.mode=='pilot')
    if a.mode in ['probes','pilot']:probes(a.output,cfg,a.mode=='pilot')
    if a.mode in ['feasibility','pilot']:feasibility(a.output,cfg)
    run.update(seconds=time.perf_counter()-started,allocated_bytes=torch.cuda.max_memory_allocated())
    write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
