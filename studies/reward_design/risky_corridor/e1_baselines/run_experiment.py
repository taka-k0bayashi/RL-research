"""E1 baseline diagnostics and learning, then a preregistered gated tradeoff study."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
import tomllib
import numpy as np
import torch
from studies.reward_design.risky_corridor.e1_baselines import learner as learn
from studies.reward_design.risky_corridor.e1_baselines.calibration import calibrate
from studies.reward_design.risky_corridor.e1_baselines.gradient_audit import run as diagnostics
from studies.reward_design.risky_corridor.bootstrap_audit.environment import DisturbedCorridor
from studies.reward_design.risky_corridor.bootstrap_audit.run_experiment import evaluate,sha
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import seed_training_rng,table,write
from studies.reward_design.risky_corridor.signal_ablation.run_experiment import append_vectors,save_vectors

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
HISTORY=ROOT/'runs/corridor-bootstrap-audit/aligned/train'


def inputs():
    paths=[*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_e1_baselines.py']
    for directory in ['bootstrap_audit','failure_estimation','signal_ablation','learning_diagnostics']:
        paths+=list((HERE.parent/directory).glob('*.py'))
    paths += [ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def reused(cfg):
    run=json.loads((HISTORY/'run.json').read_text())
    assert run['torch_version']==torch.__version__
    for k in ['updates','environments','evaluation_environments','epochs','learning_rate','failure_penalty','gae_lambda',
              'actor_clip','critic_clip','ppo_clip','entropy','minibatch_size','checkpoint_interval','seeds','disturbance_sigma']:
        assert run['config'][k]==cfg[k],k
    mapping={'C1':'M0','C4':'M2','C5':'M5'}
    result=[]
    for rec in json.loads((HISTORY/'conditions.json').read_text()):
        if rec['arm']=='E1' and rec['method'] in mapping:
            r=dict(rec);r.update(method=mapping[rec['method']],source_method=rec['source_method'],reused=True,
                history_manifest_sha256=sha(HISTORY/'manifest.json'),penalty=20.)
            result.append(r)
    return result


def require_gate(output):
    gate=json.loads((output.parent/'diagnostics/diagnostics/gate.json').read_text())
    assert gate['conditional_comparison_authorized'] and not gate['pilot'],'Gated comparison not admitted'


def train(output,cfg,stage,pilot=False):
    records=[];specs=[]
    if pilot:specs=[(m,20.,0) for m in ['M0','M1','M2','M3','M4','M5','U','Q','P']]
    elif stage=='baselines':
        records=reused(cfg)
        specs=[(m,20.,s) for s in cfg['seeds'] for m in ['M1','M3','M4']]
    else:
        require_gate(output)
        for rec in json.loads((output.parent/'baselines/conditions.json').read_text()):
            if rec['method']=='M2':
                r=dict(rec);r.update(method='U',reused=True,penalty=20.);records.append(r)
        specs=[(m,w,s) for s in cfg['seeds'] for w in cfg['penalties'] for m in ['U','Q','P'] if not(m=='U' and w==20.)]
    for rec in records:
        rec['tag']=f"{rec['method']}-weight{rec['penalty']:g}-seed{rec['seed']}"
        source=ROOT/rec.get('evaluation_directory',rec['source_directory'])/rec['evaluation_file']
        destination=output/f"evaluation-{rec['tag']}.csv";shutil.copy2(source,destination)
        rec['evaluation_file']=destination.name
        rec['evaluation_directory']=output.relative_to(ROOT).as_posix()
        rec.update(calibration_executed_steps=0,calibration_allocated_steps=0,calibration_episodes=0,calibration_failures=0)
    write(output/'conditions.json',records)
    for method,penalty,seed in specs:
        settings=dict(cfg,failure_penalty=penalty,beta=0.)
        tag=f'{method}-weight{penalty:g}-seed{seed}';start=time.perf_counter()
        torch.manual_seed(seed);policy=learn.Policy().to('cuda:0')
        actor=torch.optim.Adam(learn.actor_parameters(policy),lr=cfg['learning_rate'])
        critic=torch.optim.Adam(learn.critic_parameters(policy,method),lr=cfg['learning_rate'])
        env=DisturbedCorridor(cfg['environments'],'cuda:0',seed+1000,cfg['disturbance_sigma'])
        seed_training_rng(policy,seed,cfg['training_rng_evaluation_count'])
        write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
            cuda_allocated_bytes=torch.cuda.memory_allocated(0),parallel_environments=env.count))
        before=learn.flatten(learn.actor_parameters(policy));ds=[];ev=[];vectors={};beta_vectors=[];executed=0
        calibration_totals=dict(calibration_executed_steps=0,calibration_allocated_steps=0,calibration_episodes=0,calibration_failures=0)
        def checkpoint(step):
            p=output/f'checkpoints/{tag}-step{step}.npz';p.parent.mkdir(exist_ok=True)
            np.savez_compressed(p,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
        def assess(step):
            for noise in [0.,1.]:ev.append(dict(method=method,penalty=penalty,seed=seed,step=step,noise=noise,
                **evaluate(policy,cfg['evaluation_environments'],seed+10000,cfg['disturbance_sigma'],noise)))
        checkpoint(0);assess(0)
        for step in range(1,cfg['updates']+1):
            cal=dict(calibration_batches=0,calibration_episodes=0,calibration_executed_steps=0,calibration_allocated_steps=0,calibration_failures=0,beta_denominator=0.)
            if method=='M4':
                beta,cal,pairs=calibrate(policy,settings,40000000+seed*1000000+step*4096,cfg['training_calibration_batches'])
                settings['beta']=beta;beta_vectors.append(pairs)
            for key in calibration_totals:calibration_totals[key]+=cal[key]
            data=learn.collect(policy,env)
            stats,delta,grads=learn.update(policy,actor,critic,data,method,settings,capture=True)
            append_vectors(vectors,delta,grads);executed+=int(data['active'].sum())
            beta=settings['beta'] if method=='M4' else (.5 if method=='M3' else (1. if method=='M0' else 0.))
            ds.append(dict(method=method,penalty=penalty,seed=seed,step=step,beta=beta,**cal,executed_steps=executed,
                progress=float(data['reward'][:,:,0].sum(0).mean()*50),**stats))
            if step%cfg['checkpoint_interval']==0 or step==cfg['updates']:checkpoint(step);assess(step)
        table(output/f'diagnostics-{tag}.csv',ds);table(output/f'evaluation-{tag}.csv',ev);save_vectors(output/f'vectors-{tag}.npz',vectors)
        if beta_vectors:np.savez_compressed(output/f'calibration-{tag}.npz',pairs=np.stack(beta_vectors))
        record=dict(method=method,penalty=penalty,seed=seed,tag=tag,reused=False,updates=cfg['updates'],device='cuda:0',
            source_directory=output.relative_to(ROOT).as_posix(),source_method=f'{method}-weight{penalty:g}',evaluation_file=f'evaluation-{tag}.csv',
            executed_steps=executed,allocated_steps=cfg['updates']*128*cfg['environments'],**calibration_totals,
            total_executed_steps=executed+calibration_totals['calibration_executed_steps'],
            total_allocated_steps=cfg['updates']*128*cfg['environments']+calibration_totals['calibration_allocated_steps'],
            actor_change_l2=float((learn.flatten(learn.actor_parameters(policy))-before).norm()),seconds=time.perf_counter()-start)
        records.append(record);write(output/'conditions.json',records);print(json.dumps(record),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['pilot','diagnostics','baselines','conditional'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    cfg=tomllib.loads((HERE/'config.toml').read_text())
    if a.mode=='pilot':cfg.update(seeds=[0],updates=2,evaluation_environments=100,reference_episodes=1024,reference_replicates=3,
        baseline_episodes=1024,estimator_batches=4,diagnostic_calibration_batches=3,training_calibration_batches=2)
    start=time.perf_counter();run=dict(mode=a.mode,config=cfg,inputs=inputs(),device='cuda:0',device_name=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,python_version=sys.version)
    write(a.output/'run.json',run)
    if a.mode in ['pilot','diagnostics']:
        target=a.output/'diagnostics';target.mkdir();diagnostics(target,cfg,a.mode=='pilot')
    if a.mode in ['pilot','baselines','conditional']:train(a.output,cfg,a.mode,a.mode=='pilot')
    run.update(seconds=time.perf_counter()-start,cuda_allocated_bytes=torch.cuda.max_memory_allocated(0));write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():sha(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
