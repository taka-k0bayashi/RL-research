"""Restart all optimizers from saved60-update skill checkpoints in E1."""
import argparse
import json
from pathlib import Path
import sys
import time
import tomllib
import numpy as np
import torch
from studies.reward_design.risky_corridor.staged_safety import learner as learn
from studies.reward_design.risky_corridor.constrained_updates.evaluation import evaluate
from studies.reward_design.risky_corridor.constrained_updates.run_experiment import inputs as previous_inputs
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import load
from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import table,write
from studies.reward_design.risky_corridor.constrained_updates.verify_results import rows

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
METHODS=['T0','T1','T2','T3','T4','T5','T6','T7','GR','GP']


def inputs():
    result=previous_inputs()
    for p in [*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_staged_safety.py']:
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result


def origins():
    records=json.loads((ROOT/'runs/corridor-bootstrap-audit/aligned/train/conditions.json').read_text())
    selected=[dict(r,origin='R0') for r in records if r['arm']=='E1' and r['method']=='R0']
    records=json.loads((ROOT/'runs/corridor-e1-baselines/conditional/conditions.json').read_text())
    selected += [dict(r,origin='P10') for r in records if r['method']=='P' and r['penalty']==10.]
    for record in selected:
        folder=ROOT/record['source_directory'];name=record['source_method'];seed=record['seed']
        path=folder/f'checkpoints/{name}-seed{seed}-step60.npz'
        digest=sha(path);manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest[path.relative_to(folder).as_posix()]==digest
        ds=[r for r in rows(folder/f'diagnostics-{name}-seed{seed}.csv') if int(r['step'])<=60]
        assert len(ds)==60
        yield dict(origin=record['origin'],seed=seed,checkpoint=path.relative_to(ROOT).as_posix(),
            checkpoint_sha256=digest,source_directory=record['source_directory'],source_method=name,
            pretraining_executed_steps=int(ds[-1]['executed_steps']),pretraining_allocated_steps=60*128*128,
            pretraining_failures=sum(int(float(r['failures'])) for r in ds))


def origin_for(method):return 'R0' if method in ['T0','T1','T2','T3','GR'] else 'P10'


def schedule(cfg,mode):
    methods=METHODS if mode in ['primary','pilot'] else ['T2','T3','T6','T7','GR','GP']
    limits=[.001] if mode in ['primary','pilot'] else cfg['additional_kl']
    return [(method,kl,seed) for seed in cfg['seeds'] for kl in limits for method in methods]


def train(output,cfg,mode):
    source={(r['origin'],r['seed']):r for r in origins()};records=[]
    for method,kl,seed in schedule(cfg,mode):
        begin=time.perf_counter();origin=source[origin_for(method),seed]
        settings=dict(cfg,kl_limit=kl)
        torch.manual_seed(seed);policy=learn.Policy().cuda();load(policy,ROOT/origin['checkpoint'])
        actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam(policy.critic.parameters(),lr=cfg['learning_rate'])
        assert len(actor.state)==len(critic.state)==0
        env=DisturbedCorridor(cfg['environments'],'cuda:0',seed+100000,.8)
        # Identical fresh stage2 sampling state across methods and skill sources.
        torch.manual_seed(90000000+seed)
        tag=f'{method}-kl{kl:g}-seed{seed}';state={};ds=[];ev=[];deltas=[];gradients=[];proposals=[]
        write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
            cuda_allocated_bytes=torch.cuda.memory_allocated(),parallel_environments=env.count,
            actor_optimizer_states=len(actor.state),critic_optimizer_states=len(critic.state),source=origin))
        def checkpoint(step):
            path=output/f'checkpoints/{tag}-post{step}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        def assess(step):
            for noise in [0.,1.]:
                value,_=evaluate(policy,cfg['evaluation_environments'],19000000+seed,.8,noise)
                ev.append(dict(method=method,origin=origin['origin'],kl_limit=kl,seed=seed,post_step=step,
                    total_updates=60+step,noise=noise,**value))
        checkpoint(0);assess(0)
        for step in range(1,cfg['updates']+1):
            data=learn.collect(policy,env)
            summary,delta,grad,proposal=learn.update(policy,actor,critic,data,method,settings,state,
                110000000+seed*1000000+step*1000)
            ds.append(dict(method=method,origin=origin['origin'],kl_limit=kl,seed=seed,post_step=step,total_updates=60+step,
                main_steps=int(data['active'].sum()),main_failures=int(data['reward'][:,:,2].sum()),
                acceleration_log_std=float(policy.log_std[0]),turn_log_std=float(policy.log_std[1]),**summary))
            deltas.append(delta.cpu().numpy());gradients.append(grad.cpu().numpy());proposals.append(proposal.cpu().numpy())
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:checkpoint(step);assess(step)
        table(output/f'diagnostics-{tag}.csv',ds);table(output/f'evaluation-{tag}.csv',ev)
        np.savez_compressed(output/f'vectors-{tag}.npz',deltas=np.stack(deltas),gradients=np.stack(gradients),proposals=np.stack(proposals))
        path=output/f'checkpoints/{tag}-post{cfg["updates"]}.npz'
        record=dict(method=method,origin=origin['origin'],kl_limit=kl,seed=seed,tag=tag,source=origin,
            checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),post_updates=cfg['updates'],device='cuda:0',
            evaluation_file=f'evaluation-{tag}.csv',diagnostics_file=f'diagnostics-{tag}.csv',
            main_executed_steps=sum(r['main_steps'] for r in ds),main_allocated_steps=cfg['updates']*128*cfg['environments'],
            main_failures=sum(r['main_failures'] for r in ds),
            candidate_episodes=sum(r['candidate_episodes'] for r in ds),candidate_executed_steps=sum(r['candidate_executed_steps'] for r in ds),
            candidate_failures=sum(r['candidate_failures'] for r in ds),seconds=time.perf_counter()-begin)
        records.append(record);write(output/'conditions.json',records);print(json.dumps(record),flush=True)


def probe(output,cfg,input_folders,pilot=False):
    selected=list(origins());checkpoints=[]
    if pilot:selected=selected[:1]
    for r in selected:checkpoints.append(dict(method=r['origin'],origin=r['origin'],seed=r['seed'],kl_limit=0.,phase='before',checkpoint=r['checkpoint']))
    for folder in input_folders:
        for rec in json.loads((folder/'conditions.json').read_text()):
            if pilot and rec['method']!='T0':continue
            checkpoints.append(dict(method=rec['method'],origin=rec['origin'],seed=rec['seed'],kl_limit=rec['kl_limit'],phase='after',checkpoint=rec['checkpoint']))
    results=[];courses=[]
    for rec in checkpoints:
        path=ROOT/rec['checkpoint'];rec['checkpoint_sha256']=sha(path)
        policy=learn.Policy().cuda();load(policy,path)
        for speed in cfg['probe_speeds']:
            for noise in [0.,1.]:
                value,group=evaluate(policy,cfg['probe_episodes'],29000000+rec['seed'],.8,noise,fixed_speed=speed)
                identity={k:v for k,v in rec.items() if k not in ['checkpoint','checkpoint_sha256']}
                results.append(dict(**identity,body_speed=speed,noise=noise,**value))
                courses.extend(dict(**identity,body_speed=speed,noise=noise,**c) for c in group)
        table(output/'probes.csv',results);table(output/'probe_courses.csv',courses)
        write(output/'checkpoint_inputs.json',checkpoints)
        print(json.dumps(dict(stage='probe',method=rec['method'],seed=rec['seed'],phase=rec['phase'],kl=rec['kl_limit'])),flush=True)


def historical(output,cfg):
    checkpoints=[];records=list(origins())
    for r in records:
        path=ROOT/r['source_directory']/f"checkpoints/{r['source_method']}-seed{r['seed']}-step120.npz"
        checkpoints.append(dict(method=r['origin'],seed=r['seed'],checkpoint=path.relative_to(ROOT).as_posix()))
    for rec in json.loads((ROOT/'runs/corridor-constrained-updates/train5/conditions.json').read_text()):
        if rec['method'] in ['A3','A4','A5']:
            checkpoints.append(dict(method=rec['method'],seed=rec['seed'],checkpoint=rec['checkpoint']))
    evaluations=[]
    for rec in checkpoints:
        path=ROOT/rec['checkpoint'];rec['sha256']=sha(path)
        policy=learn.Policy().cuda();load(policy,path)
        for noise in [0.,1.]:
            value,_=evaluate(policy,cfg['evaluation_environments'],19000000+rec['seed'],.8,noise)
            evaluations.append(dict(method=rec['method'],seed=rec['seed'],noise=noise,**value))
    table(output/'historical_evaluation.csv',evaluations);write(output/'checkpoint_inputs.json',checkpoints)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['pilot','primary','kl','probes','historical'],required=True)
    p.add_argument('--input',type=Path,nargs='*',default=[]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    if a.mode=='pilot':cfg.update(seeds=[0],updates=2,evaluation_environments=1000,probe_episodes=100)
    start=time.perf_counter();run=dict(mode=a.mode,config=cfg,inputs=inputs(),actual_device='cuda:0',
        device_name=torch.cuda.get_device_name(0),torch_version=torch.__version__,python_version=sys.version)
    write(a.output/'run.json',run)
    if a.mode in ['primary','kl','pilot']:train(a.output,cfg,a.mode)
    if a.mode=='probes':probe(a.output,cfg,a.input)
    if a.mode=='pilot':probe(a.output,cfg,[a.output],True)
    if a.mode=='historical':historical(a.output,cfg)
    run.update(seconds=time.perf_counter()-start,allocated_bytes=torch.cuda.max_memory_allocated());write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
