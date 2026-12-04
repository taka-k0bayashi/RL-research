"""C0-C5 failure estimators, two scales, replay and independent evaluation."""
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
from studies.reward_design.risky_corridor.failure_estimation.learner import (
    Policy,actor_parameters,critic_parameters,collect,update,flatten)
from studies.reward_design.risky_corridor.signal_ablation import learner as prior
from studies.reward_design.risky_corridor.signal_ablation.run_experiment import append_vectors,save_vectors
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import evaluate,seed_training_rng,table,write
from rl_lab.envs.risky_corridor import RiskyCorridor

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
HISTORY=ROOT/'runs/corridor-signal-ablation/train'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))


def inputs():
    paths=[*HERE.glob('*.py'),HERE/'config.toml',ROOT/'lab/tests/test_corridor_failure_estimation.py',
        ROOT/'studies/reward_design/risky_corridor/signal_ablation/learner.py',
        ROOT/'studies/reward_design/risky_corridor/signal_ablation/run_experiment.py',
        ROOT/'studies/reward_design/risky_corridor/signal_ablation/verify_results.py',
        ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/learner.py',
        ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/run_experiment.py',
        ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def optimizers(policy,method,config):
    return (torch.optim.Adam(actor_parameters(policy),lr=config['learning_rate']),
            torch.optim.Adam(critic_parameters(policy,method),lr=config['learning_rate']))


def verify_history(config):
    run=json.loads((HISTORY/'run.json').read_text())
    for key in ['updates','environments','evaluation_environments','epochs','learning_rate','failure_penalty',
                'gae_lambda','actor_clip','critic_clip','ppo_clip','entropy','minibatch_size','checkpoint_interval','seeds']:
        assert run['config'][key]==config[key],key
    assert run['device']=='cuda:0' and run['torch_version']==torch.__version__
    for name,sha in run['inputs'].items():assert digest(ROOT/name)==sha,name
    for name,sha in json.loads((HISTORY/'manifest.json').read_text()).items():assert digest(HISTORY/name)==sha,name
    return run


def train(output,config,pilot=False):
    records=[]
    if not pilot:
        verify_history(config)
        history=json.loads((HISTORY/'conditions.json').read_text())
        for record in history:
            if record['method'] not in ['B1','B3']:continue
            method={'B1':'C0','B3':'C4'}[record['method']]
            records.append(dict(**{k:v for k,v in record.items() if k!='method'},method=method,scale='dynamic',reused=True,
                source_method=record['method'],source_directory=HISTORY.relative_to(ROOT).as_posix(),
                source_manifest_sha256=digest(HISTORY/'manifest.json')))
        write(output/'conditions.json',records)
    for scale in config['scales']:
        settings=dict(config,scale_mode=scale)
        for seed in config['seeds']:
            for method in config['methods']:
                if not pilot and scale=='dynamic' and method in ['C0','C4']:continue
                tag=f'{scale}-{method}-seed{seed}'
                start=time.perf_counter();torch.manual_seed(seed)
                policy=Policy().to('cuda:0');actor,critic=optimizers(policy,method,settings)
                env=RiskyCorridor(config['environments'],'cuda:0',seed+1000)
                seed_training_rng(policy,seed,config['evaluation_environments'])
                write(output/f'startup-{tag}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
                    cuda_allocated_bytes=torch.cuda.memory_allocated(0),parallel_environments=env.count))
                before=flatten(actor_parameters(policy)).clone();diagnostics=[];evaluations=[];vectors={};executed=0;update_seconds=0.
                def checkpoint(step):
                    path=output/f'checkpoints/{tag}-step{step}.npz';path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
                def assess(step):
                    for noise in [0.,1.]:evaluations.append(dict(method=method,scale=scale,seed=seed,step=step,noise=noise,
                        **evaluate(policy,config['evaluation_environments'],seed+10000,noise=noise)))
                checkpoint(0);assess(0)
                for step in range(1,config['updates']+1):
                    begin=time.perf_counter();data=collect(policy,env)
                    stats,delta,grads=update(policy,actor,critic,data,method,settings,capture=True)
                    update_seconds+=time.perf_counter()-begin
                    executed+=int(data['active'].sum());append_vectors(vectors,delta,grads)
                    diagnostics.append(dict(method=method,scale=scale,seed=seed,step=step,executed_steps=executed,
                        progress=float(data['reward'][:,:,0].sum(0).mean()*50),**stats))
                    if step%config['checkpoint_interval']==0 or step==config['updates']:
                        checkpoint(step);assess(step)
                table(output/f'diagnostics-{tag}.csv',diagnostics);table(output/f'evaluation-{tag}.csv',evaluations)
                save_vectors(output/f'vectors-{tag}.npz',vectors)
                change=float((flatten(actor_parameters(policy))-before).norm())
                assert change>0
                records.append(dict(method=method,scale=scale,seed=seed,reused=False,source_method=f'{scale}-{method}',
                    source_directory=output.relative_to(ROOT).as_posix(),updates=config['updates'],device='cuda:0',
                    actor_change_l2=change,executed_steps=executed,allocated_steps=config['updates']*128*config['environments'],
                    update_seconds=update_seconds,seconds=time.perf_counter()-start))
                write(output/'conditions.json',records);print(json.dumps(records[-1]),flush=True)


def rollout_hash(data):
    h=hashlib.sha256()
    for key in sorted(data):h.update(data[key].cpu().numpy().tobytes())
    return h.hexdigest()


def sources(seed,config):
    torch.manual_seed(seed);p=Policy().to('cuda:0')
    seed_training_rng(p,seed,config['evaluation_environments'])
    data=collect(p,RiskyCorridor(config['environments'],'cuda:0',seed+1000))
    yield 'initial',p,data,dict(replay_updates=0,first_zero_update=0,preceding_failures=-1)
    for method in ['B1','B3']:
        logged=read(HISTORY/f'diagnostics-{method}-seed{seed}.csv')
        first=next(int(r['step']) for r in logged if int(r['failures'])==0)
        torch.manual_seed(seed);p=Policy().to('cuda:0')
        actor=torch.optim.Adam(actor_parameters(p),lr=config['learning_rate'])
        critic=torch.optim.Adam(prior.critic_parameters(p,method),lr=config['learning_rate'])
        env=RiskyCorridor(config['environments'],'cuda:0',seed+1000)
        seed_training_rng(p,seed,config['evaluation_environments'])
        for step in range(1,first+1):
            data=collect(p,env)
            failures=int(data['reward'][:,:,2].sum())
            assert failures==int(logged[step-1]['failures']),(method,seed,step,'failures')
            progress=float(data['reward'][:,:,0].sum(0).mean()*50)
            assert np.isclose(progress,float(logged[step-1]['progress']),rtol=1e-5,atol=1e-5),(method,seed,step,'progress')
            if step==first:
                assert failures==0 and (first==1 or int(logged[step-2]['failures'])>0)
                yield method+'_first_zero',p,data,dict(replay_updates=first-1,first_zero_update=first,
                    preceding_failures=int(logged[step-2]['failures']) if first>1 else -1)
            else:
                prior.update(p,actor,critic,data,method,config)


def paired(output,config,pilot=False):
    verify_history(config)
    rows=[];evaluation=[];vectors={};panels=[]
    seeds=config['seeds'][:1] if pilot else config['seeds']
    for seed in seeds:
        for source,policy,data,meta in sources(seed,config):
            sha=rollout_hash(data);panel=dict(seed=seed,source=source,rollout_sha256=sha,**meta)
            panels.append(panel)
            path=output/f'checkpoints/{source}-seed{seed}.npz';path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
            before={noise:evaluate(policy,config['paired_evaluation_environments'],seed+60000,noise=noise) for noise in [0.,1.]}
            for scale in config['scales']:
                settings=dict(config,scale_mode=scale)
                for method in config['methods']:
                    candidate=copy.deepcopy(policy);actor,critic=optimizers(candidate,method,settings)
                    torch.manual_seed(seed+90000)
                    stats,delta,grads=update(candidate,actor,critic,data,method,settings,measure_after=True,capture=True)
                    append_vectors(vectors,delta,grads)
                    rows.append(dict(**panel,method=method,scale=scale,adam_state='fresh_zero_moments',**stats))
                    for noise in [0.,1.]:
                        after=evaluate(candidate,config['paired_evaluation_environments'],seed+60000,noise=noise)
                        row=dict(**panel,method=method,scale=scale,noise=noise,
                            evaluation_seed=seed+60000,evaluation_episodes=config['paired_evaluation_environments'])
                        for key in before[noise]:
                            row['before_'+key]=before[noise][key];row['after_'+key]=after[key]
                            row['delta_'+key]=after[key]-before[noise][key]
                        evaluation.append(row)
            print(json.dumps(dict(**panel,paired_conditions=len(config['methods'])*len(config['scales']))),flush=True)
    table(output/'paired_gradients.csv',rows);table(output/'independent_evaluation.csv',evaluation)
    save_vectors(output/'paired_vectors.npz',vectors);write(output/'panels.json',panels)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['pilot','paired','paired-pilot','train'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    config=tomllib.loads((HERE/'config.toml').read_text())
    if a.mode=='pilot':config.update(seeds=[0],updates=3)
    if a.mode=='paired-pilot':config['paired_evaluation_environments']=100
    begin=time.perf_counter()
    run=dict(mode=a.mode,config=config,inputs=inputs(),device='cuda:0',device_name=torch.cuda.get_device_name(0),
        python_version=sys.version,torch_version=torch.__version__,history_manifest_sha256=digest(HISTORY/'manifest.json'))
    write(a.output/'run.json',run)
    if a.mode in ['paired','paired-pilot']:paired(a.output,config,a.mode=='paired-pilot')
    else:train(a.output,config,a.mode=='pilot')
    run.update(seconds=time.perf_counter()-begin,cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    assert run['cuda_allocated_bytes']>0
    write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():digest(p) for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
