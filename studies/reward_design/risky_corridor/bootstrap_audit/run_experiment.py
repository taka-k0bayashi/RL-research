"""Frozen-gradient audit, target/Actor factorial and noisy Corridor controls."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import tomllib
import numpy as np
import torch
from studies.reward_design.risky_corridor.bootstrap_audit import learner as learn
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.gradient_audit import run as gradients
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import seed_training_rng,table,write
from studies.reward_design.risky_corridor.signal_ablation.run_experiment import append_vectors,save_vectors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
METHODS=['R0','PPO','C0','C1','C4','C5']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    paths=[*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_bootstrap_audit.py']
    for directory in ['signal_ablation','failure_estimation','learning_diagnostics']:
        paths += list((HERE.parent/directory).glob('*.py'))
    paths += [ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


@torch.no_grad()
def evaluate(policy,count,seed,sigma,noise=0.,controller=None):
    env=DisturbedCorridor(count,'cuda:0',seed,sigma);obs=env.reset()
    gen=torch.Generator(device='cuda:0').manual_seed(seed+900000)
    reward=torch.zeros(count,3,device='cuda:0');length=torch.zeros(count,device='cuda:0');stationary=length.clone()
    for _ in range(env.horizon):
        if controller:
            action=env.controller()
            if controller=='speed4.5':action[:,0]=((4.5-env.v)/(env.acceleration*env.dt)).clamp(-1,1)
        else:
            dist=policy.distribution(obs)
            action=(dist.mean+noise*dist.stddev*torch.randn(dist.mean.shape,device='cuda:0',generator=gen)).tanh()
        obs,r,info=env.step(action);reward+=r;length+=info['active'];stationary+=info['stationary']
    return dict(progress=float((reward[:,0]*50).mean()),failure=float(reward[:,2].mean()),
        failure_count=int(reward[:,2].sum()),stationary=float((stationary/length.clamp_min(1)).mean()),episodes=count)


def feasibility(output,cfg,pilot=False):
    rows=[];count=1000 if pilot else cfg['feasibility_episodes']
    for controller in ['maximum_acceleration','speed4.5']:
        for seed in cfg['seeds']:
            rows.append(dict(controller=controller,seed=seed,sigma=cfg['disturbance_sigma'],
                **evaluate(None,count,seed+400000,cfg['disturbance_sigma'],controller=controller)))
    admitted=any(all(r['progress']>=35 and r['failure']<=.05 for r in rows if r['controller']==controller)
                 for controller in ['maximum_acceleration','speed4.5'])
    table(output/'feasibility.csv',rows)
    write(output/'admission.json',dict(feasible=admitted,minimum_progress=35,maximum_failure=.05,
        sigma=cfg['disturbance_sigma'],episodes_per_condition=count,controllers=2,seeds=cfg['seeds'],pilot=pilot))
    assert admitted,'E1 feasibility failed; no E1 training admitted'


def schedule(cfg,pilot):
    records=[]
    if not pilot:
        source=ROOT/'runs/corridor-failure-estimation/train'
        old=json.loads((source/'run.json').read_text())
        assert old['torch_version']==torch.__version__
        for k in ['updates','environments','epochs','learning_rate','failure_penalty','gae_lambda','actor_clip','critic_clip','ppo_clip','entropy','minibatch_size','checkpoint_interval','seeds']:
            assert old['config'][k]==cfg[k],k
        for rec in json.loads((source/'conditions.json').read_text()):
            if rec['scale']!='dynamic' or rec['method'] not in ['C0','C1','C4','C5']:continue
            record=dict(rec);record.update(arm='E0',sigma=0.,reused=True,history_run_sha256=sha(source/'run.json'))
            records.append(record)
    for arm in ['E0','E1','actor095_target100','actor100_target095']:
        for seed in cfg['seeds']:
            methods=METHODS if arm in ['E0','E1'] else ['C0']
            for method in methods:
                if not pilot and arm=='E0' and method in ['C0','C1','C4','C5']:continue
                records.append(dict(arm=arm,method=method,seed=seed,reused=False,
                    sigma=cfg['disturbance_sigma'] if arm=='E1' else 0.))
    return records


def require_admission(output,cfg):
    folder=output.parent/'feasibility'
    gate=json.loads((folder/'admission.json').read_text())
    assert gate['feasible'] and not gate['pilot'] and gate['sigma']==cfg['disturbance_sigma']
    assert gate['seeds']==cfg['seeds'] and gate['episodes_per_condition']==cfg['feasibility_episodes']
    with (folder/'feasibility.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==2*len(cfg['seeds'])
    assert any(all(float(r['progress'])>=35 and float(r['failure'])<=.05 for r in rows if r['controller']==controller)
               for controller in ['maximum_acceleration','speed4.5'])


def train(output,cfg,pilot=False):
    if not pilot:require_admission(output,cfg)
    records=[]
    for item in schedule(cfg,pilot):
        arm,method,seed=item['arm'],item['method'],item['seed'];tag=f'{arm}-{method}-seed{seed}'
        if item['reused']:
            folder=ROOT/item['source_directory'];prefix=item['source_method']
            evaluation=[]
            for step in range(0,cfg['updates']+1,cfg['checkpoint_interval']):
                with np.load(folder/f'checkpoints/{prefix}-seed{seed}-step{step}.npz',allow_pickle=False) as raw:
                    torch.manual_seed(seed);policy=learn.Policy().to('cuda:0')
                    policy.load_state_dict({k:torch.as_tensor(raw[k],device='cuda:0') for k in raw.files})
                for noise in [0.,1.]:evaluation.append(dict(method=method,arm=arm,seed=seed,step=step,noise=noise,
                    **evaluate(policy,cfg['evaluation_environments'],seed+10000,0.,noise)))
            table(output/f'evaluation-{tag}.csv',evaluation)
            item['evaluation_file']=f'evaluation-{tag}.csv';records.append(item);write(output/'conditions.json',records)
            continue
        begin=time.perf_counter();settings=dict(cfg)
        if arm=='actor095_target100':settings.update(failure_actor_lambda=.95,failure_target_lambda=1.)
        if arm=='actor100_target095':settings.update(failure_actor_lambda=1.,failure_target_lambda=.95)
        torch.manual_seed(seed);policy=learn.Policy().to('cuda:0')
        actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam(learn.critic_parameters(policy,method),lr=cfg['learning_rate'])
        env=DisturbedCorridor(cfg['environments'],'cuda:0',seed+1000,item['sigma'])
        seed_training_rng(policy,seed,cfg['training_rng_evaluation_count'])
        write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
            cuda_allocated_bytes=torch.cuda.memory_allocated(0),parallel_environments=env.count))
        before=learn.flatten(learn.actor_parameters(policy));diagnostics=[];evaluation=[];vectors={};executed=0
        def checkpoint(step):
            path=output/f'checkpoints/{tag}-step{step}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        def assess(step):
            for noise in [0.,1.]:evaluation.append(dict(method=method,arm=arm,seed=seed,step=step,noise=noise,
                **evaluate(policy,cfg['evaluation_environments'],seed+10000,item['sigma'],noise)))
        checkpoint(0);assess(0)
        for step in range(1,cfg['updates']+1):
            data=learn.collect(policy,env)
            stats,delta,grads=learn.update(policy,actor,critic,data,method,settings,capture=True)
            if method in ['C0','C1']:
                stats['failure_actor_lambda']=settings.get('failure_actor_lambda',1. if method=='C1' else .95)
                stats['failure_target_lambda']=settings.get('failure_target_lambda',1. if method=='C1' else .95)
                stats['failure_gae_lambda']=stats['failure_actor_lambda']
            append_vectors(vectors,delta,grads);executed+=int(data['active'].sum())
            diagnostics.append(dict(method=method,arm=arm,seed=seed,step=step,executed_steps=executed,
                progress=float(data['reward'][:,:,0].sum(0).mean()*50),**stats))
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:checkpoint(step);assess(step)
        table(output/f'diagnostics-{tag}.csv',diagnostics);table(output/f'evaluation-{tag}.csv',evaluation)
        save_vectors(output/f'vectors-{tag}.npz',vectors)
        item.update(updates=cfg['updates'],device='cuda:0',actor_change_l2=float((learn.flatten(learn.actor_parameters(policy))-before).norm()),
            executed_steps=executed,allocated_steps=cfg['updates']*128*cfg['environments'],seconds=time.perf_counter()-begin,
            source_directory=output.relative_to(ROOT).as_posix(),source_method=f'{arm}-{method}',evaluation_file=f'evaluation-{tag}.csv')
        records.append(item);write(output/'conditions.json',records);print(json.dumps(item),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['pilot','gradients','feasibility','train'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    if a.mode=='pilot':cfg.update(seeds=[0],updates=2,evaluation_environments=100,reference_episodes=2048,
        reference_replicates=2,baseline_episodes=1024,estimator_batches=4)
    start=time.perf_counter();run=dict(mode=a.mode,config=cfg,inputs=inputs(),device='cuda:0',device_name=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,python_version=sys.version)
    write(a.output/'run.json',run)
    if a.mode in ['pilot','gradients']:
        target=a.output/'gradients';target.mkdir();gradients(target,cfg,a.mode=='pilot')
    if a.mode in ['pilot','feasibility']:feasibility(a.output,cfg,a.mode=='pilot')
    if a.mode in ['pilot','train']:train(a.output,cfg,a.mode=='pilot')
    run.update(seconds=time.perf_counter()-start,cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
