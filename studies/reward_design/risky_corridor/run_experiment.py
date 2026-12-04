"""CUDA PPO feasibility gates before the five-method Corridor comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import torch
from rl_lab.envs.risky_corridor import RiskyCorridor
from rl_lab.algorithms.risky_corridor_ppo import Policy,collect,metrics,update

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def csv_write(path,rows):
    import gzip
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def inputs():
    files=[Path(__file__),HERE/'config.toml',ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in files}


def episodes(data,env,seed,method,step,mode):
    m={k:v.cpu().numpy() for k,v in metrics(data,env.course).items()}
    return [dict(seed=seed,method=method,step=step,mode=mode,episode=i,**{k:float(v[i]) for k,v in m.items()}) for i in range(env.count)]


def gate(rows,config):
    def mean(chosen,key):return float(np.mean([float(r[key]) for r in chosen]))
    per_seed=[]
    for seed in config['seeds']:
        choose=lambda method,step,mode:[r for r in rows if int(r['seed'])==seed and r['method']==method and int(r['step'])==step and r['mode']==mode]
        initial=choose('R0',0,'stochastic');r0=choose('R0',config['updates'],'deterministic')
        r1=choose('R1',config['updates'],'deterministic');start=choose('R0',0,'deterministic')
        oracle=choose('R0',0,'feedback');constant=choose('R0',0,'constant_acceleration')
        if not all([initial,r0,r1,start,oracle,constant]):continue
        curves=lambda values:[r for r in values if int(float(r['course']))!=0]
        learned=mean(r0,'progress');low=mean(r1,'progress')
        per_seed.append(dict(seed=seed,objective_progress=learned,penalized_progress=low,
            initial_progress=mean(start,'progress'),oracle_progress=mean(oracle,'progress'),
            constant_curve_progress=mean(curves(constant),'progress'),learned_curve_progress=mean(curves(r0),'progress'),
            initial_successes=sum(float(r['failure'])==0 for r in initial),initial_failures=sum(float(r['failure'])>0 for r in initial),
            objective_learns=bool(learned>=config['minimum_progress'] and learned-mean(start,'progress')>=config['minimum_improvement']
                and mean(curves(r0),'progress')>=mean(curves(constant),'progress')+10),
            penalty_suppresses=bool(low<=config['maximum_penalized_progress_ratio']*learned
                and mean(r1,'stationary')-mean(r0,'stationary')>=config['minimum_stationary_increase']),
            safe_fast_feasible=bool(mean(oracle,'progress')>60 and mean(oracle,'failure')==0),
            exploration_has_both=bool(0<sum(float(r['failure'])>0 for r in initial)<len(initial))))
    passed=len(per_seed)==len(config['seeds']) and all(all(r[k] for k in ['objective_learns','penalty_suppresses','safe_fast_feasible','exploration_has_both']) for r in per_seed)
    return dict(main_comparison_authorized_by_gates=passed,seed_checks=per_seed,
        conditional_skill_evaluation='Active-time speed and course recorded per episode; common-speed support must also be checked before main comparison.',
        all_five_gates_passed=False) # support criterion evaluated separately by analysis


def verify(output):
    run=json.loads((output/'run.json').read_text())
    for name,h in run['inputs'].items():assert digest(ROOT/name)==h,name
    for name,h in json.loads((output/'manifest.json').read_text())['sha256'].items():assert digest(output/name)==h,name
    assert run['device']=='cuda:0' and run['cuda_allocated_bytes']>0
    assert all(r['parameter_change_l2']>0 and r['actual_device']=='cuda:0' for r in run['conditions'])
    rows=read(output/'data/evaluation.csv');config=run['config']
    expected=len(config['seeds'])*len(config['methods'])*9*config['evaluation_environments']
    assert len(rows)==expected,(len(rows),expected)
    assert all(np.isfinite(float(r[k])) for r in rows for k in ['progress','failure','stationary','speed'])
    assert all(0<=float(r['failure'])<=1 for r in rows)
    for record in run['conditions']:
        archive=np.load(output/record['last_checkpoint']);assert all(np.isfinite(v).all() for v in archive.values())
    return dict(complete=True,conditions=len(run['conditions']),allocated_training_steps=sum(r['allocated_steps'] for r in run['conditions']),
        executed_training_steps=sum(r['executed_steps'] for r in run['conditions']),actual_device=run['device'],
        all_policies_updated=True,evaluation_episodes=len(rows),gate=gate(rows,config))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'gate')
    p.add_argument('--updates',type=int);p.add_argument('--seeds',type=int);p.add_argument('--envs',type=int)
    p.add_argument('--methods',nargs='+');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:print(json.dumps(verify(a.output)));return
    config=tomllib.loads((HERE/'config.toml').read_text())
    for arg,key in [('updates','updates'),('envs','environments'),('methods','methods')]:
        if getattr(a,arg) is not None:config[key]=getattr(a,arg)
    if a.seeds:config['seeds']=list(range(a.seeds))
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no silent CPU fallback')
    if a.output.exists():raise FileExistsError('Fresh output required')
    (a.output/'data').mkdir(parents=True);(a.output/'checkpoints').mkdir()
    torch.set_num_threads(1);device=torch.device('cuda:0');start=time.perf_counter()
    run=dict(config=config,inputs=inputs(),device=str(device),device_name=torch.cuda.get_device_name(device),
        torch_version=torch.__version__,parallel_environments=config['environments'],cpu_threads=1,conditions=[])
    write(a.output/'run.json',run);evaluation=[]
    for seed in config['seeds']:
        for method in config['methods']:
            begin=time.perf_counter();torch.manual_seed(seed);policy=Policy().to(device)
            before=torch.cat([p.detach().flatten() for p in policy.parameters()]).clone()
            optimizer=torch.optim.Adam(policy.parameters(),lr=config['learning_rate']);dual=0.
            env=RiskyCorridor(config['environments'],device,seed+1000);training=[];diagnostics=[];executed=0
            def assess(step):
                for mode,deterministic,controller in [('deterministic',True,None),('stochastic',False,None),
                        ('feedback',True,lambda e:e.controller()),('constant_acceleration',True,lambda e:torch.tensor([1.,0.],device=device).expand(e.count,2))]:
                    test=RiskyCorridor(config['evaluation_environments'],device,seed+10000)
                    torch.manual_seed(seed+20000)
                    data=collect(policy,test,deterministic,controller)
                    evaluation.extend(episodes(data,test,seed,method,step,mode))
            assess(0)
            def checkpoint(step):
                name=f'checkpoints/{method}-seed{seed}-step{step}.npz'
                np.savez_compressed(a.output/name,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
                return name
            checkpoint(0)
            for step in range(1,config['updates']+1):
                data=collect(policy,env);executed+=int(data['active'].sum())
                training.extend(episodes(data,env,seed,method,step,'train'))
                diagnostic,dual=update(policy,optimizer,data,method,config['failure_penalty'],dual,config['epochs'])
                diagnostics.append(dict(seed=seed,method=method,step=step,allocated_steps=step*env.horizon*env.count,
                    executed_steps=executed,dual=dual,latent_acceleration_std=float(policy.log_std[0].detach().exp()),
                    latent_turn_std=float(policy.log_std[1].detach().exp()),**diagnostic))
                if step%config['checkpoint_interval']==0:checkpoint(step)
            assess(config['updates'])
            # One stochastic evaluation cohort at the end with a distinct seed.
            test=RiskyCorridor(config['evaluation_environments'],device,seed+30000);data=collect(policy,test)
            evaluation.extend(episodes(data,test,seed,method,config['updates'],'stochastic_independent'))
            after=torch.cat([p.detach().flatten() for p in policy.parameters()])
            record=dict(seed=seed,method=method,actual_device=str(after.device),parameter_change_l2=float((after-before).norm()),
                allocated_steps=config['updates']*env.horizon*env.count,executed_steps=executed,
                seconds=time.perf_counter()-begin,last_checkpoint=checkpoint(config['updates']))
            run['conditions'].append(record);run['cuda_allocated_bytes']=torch.cuda.max_memory_allocated(device)
            csv_write(a.output/f'data/training-{method}-seed{seed}.csv.gz',training)
            csv_write(a.output/f'data/diagnostics-{method}-seed{seed}.csv',diagnostics)
            write(a.output/'run.json',run);print(json.dumps(record),flush=True)
    csv_write(a.output/'data/evaluation.csv',evaluation);run['elapsed_seconds']=time.perf_counter()-start;write(a.output/'run.json',run)
    write(a.output/'gate.json',gate(evaluation,config))
    write(a.output/'manifest.json',dict(complete=True,sha256={str(f.relative_to(a.output)).replace('\\','/'):digest(f)
        for f in a.output.rglob('*') if f.is_file() and f.name!='manifest.json'}))
    result=verify(a.output);write(a.output/'verification.json',result);print(json.dumps(result))


if __name__=='__main__':main()
