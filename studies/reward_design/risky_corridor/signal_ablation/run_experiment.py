"""Paired gradient diagnostics first, then 25 matched learning conditions."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import tomllib
import numpy as np
import torch
from studies.reward_design.risky_corridor.signal_ablation.learner import (
    Policy, actor_parameters, critic_parameters, collect, gae, update, flatten)
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import evaluate,seed_training_rng,table,write
from rl_lab.envs.risky_corridor import RiskyCorridor

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def optimizers(policy,method,config):
    return (torch.optim.Adam(actor_parameters(policy),lr=config['learning_rate']),
            torch.optim.Adam(critic_parameters(policy,method),lr=config['learning_rate']))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    files=[HERE/'run_experiment.py',HERE/'learner.py',HERE/'config.toml',
           ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/learner.py',
           ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/run_experiment.py',
           ROOT/'lab/src/rl_lab/envs/risky_corridor.py',ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}


def saved(path):
    with np.load(path,allow_pickle=False) as raw:
        return {k:torch.as_tensor(raw[k],device='cuda:0') for k in raw.files}


def load_net(net,state):
    net.load_state_dict({k.removeprefix('critic.'):v for k,v in state.items() if k.startswith('critic.')})


def append_vectors(storage,delta,grads):
    for key,value in zip(['delta','goal','failure','residual','mc_goal'],[delta,*grads]):
        storage.setdefault(key,[]).append(value.detach().cpu().numpy())


def save_vectors(path,storage):
    np.savez_compressed(path,**{k:np.stack(v) for k,v in storage.items()})


def paired(output,config,history):
    rows=[];historical=[];vectors={};checkpoint_inputs={}
    sources=[('initial',0),('R1',20),('R1',120),('PPO_standard',20),('PPO_standard',120)]
    for seed in config['seeds']:
        for source,step in sources:
            torch.manual_seed(seed)
            policy=Policy().to('cuda:0')
            reference='initial_goal_value'
            state=None
            if source!='initial':
                path=history/f'checkpoints/{source}-seed{seed}-step{step}.npz'
                state=saved(path);checkpoint_inputs[path.name]=digest(path)
                policy.actor.load_state_dict({k.removeprefix('actor.'):v for k,v in state.items() if k.startswith('actor.')})
                with torch.no_grad():policy.log_std.copy_(state['log_std'])
                reference_path=history/f'checkpoints/R1-seed{seed}-step{step}.npz'
                load_net(policy.critic,saved(reference_path));checkpoint_inputs[reference_path.name]=digest(reference_path)
                reference='paired_R1_goal_value'
            # Controlled common values, not a reconstruction of historical composite value.
            policy.combined_critic.load_state_dict(policy.critic.state_dict())
            torch.manual_seed(seed+30000)
            data=collect(policy,RiskyCorridor(config['environments'],'cuda:0',seed+40000))
            hasher=hashlib.sha256()
            for key in ['obs','latent','logp','reward','active']:
                hasher.update(data[key].cpu().numpy().tobytes())
            rollout_sha=hasher.hexdigest()
            if state is not None:
                net=copy.deepcopy(policy.critic);load_net(net,state)
                with torch.no_grad():
                    mask=data['active'];obs=data['obs'][mask]
                    critic_obs=torch.cat([obs,data['remaining'][mask][:,None]],-1)
                    value=net(critic_obs).squeeze(-1)
                    reward=data['reward'][:,:,0]-(config['failure_penalty']*data['reward'][:,:,2] if source=='PPO_standard' else 0.)
                    values=torch.zeros_like(data['vg']);values[mask]=value
                    _,_,mc=gae(reward,values,data['active'],1.)
                    residual,_,_=gae(torch.zeros_like(reward),values,data['active'],config['gae_lambda'])
                    historical.append(dict(source=source,seed=seed,checkpoint=step,rollout_sha256=rollout_sha,
                        value_target=('combined' if source=='PPO_standard' else 'objective'),
                        failures=int(data['reward'][:,:,2].sum()),prediction_mean=float(value.mean()),
                        mc_return_mean=float(mc[mask].mean()),value_bias=float((value-mc[mask]).mean()),
                        value_rmse=float((value-mc[mask]).square().mean().sqrt()),
                        value_only_gae_mean_abs=float(residual[mask].abs().mean())))
            for method in config['methods']:
                candidate=copy.deepcopy(policy)
                a,c=optimizers(candidate,method,config)
                torch.manual_seed(seed+90000)
                stats,delta,grads=update(candidate,a,c,data,method,config,True,True)
                row=dict(source=source,seed=seed,checkpoint=step,method=method,rollout_sha256=rollout_sha,
                         controlled_value_reference=reference,adam_state='fresh_zero_moments',**stats)
                rows.append(row);append_vectors(vectors,delta,grads)
            print(json.dumps(dict(source=source,seed=seed,checkpoint=step,paired_methods=len(config['methods']))),flush=True)
    table(output/'paired_gradients.csv',rows)
    table(output/'historical_critic.csv',historical)
    save_vectors(output/'paired_vectors.npz',vectors)
    write(output/'checkpoint_inputs.json',checkpoint_inputs)


def train(output,config):
    records=[]
    for seed in config['seeds']:
        for method in config['methods']:
            begin=time.perf_counter();torch.manual_seed(seed)
            policy=Policy().to('cuda:0');a,c=optimizers(policy,method,config)
            env=RiskyCorridor(config['environments'],'cuda:0',seed+1000)
            seed_training_rng(policy,seed,config['evaluation_environments'])
            write(output/f'startup-{method}-seed{seed}.json',dict(actual_device=str(next(policy.actor.parameters()).device),
                  cuda_allocated_bytes=torch.cuda.memory_allocated(0),parallel_environments=env.count))
            before=flatten(actor_parameters(policy)).clone();diagnostics=[];evaluation=[];vectors={};executed=0;update_seconds=0.
            def checkpoint(step):
                p=output/f'checkpoints/{method}-seed{seed}-step{step}.npz';p.parent.mkdir(exist_ok=True)
                np.savez_compressed(p,**{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
            def assess(step):
                for noise in [0.,1.]:
                    evaluation.append(dict(method=method,seed=seed,step=step,noise=noise,
                        **evaluate(policy,config['evaluation_environments'],seed+10000,noise=noise)))
            checkpoint(0);assess(0)
            for step in range(1,config['updates']+1):
                start=time.perf_counter();data=collect(policy,env)
                stats,delta,grads=update(policy,a,c,data,method,config,capture=True)
                update_seconds+=time.perf_counter()-start
                executed+=int(data['active'].sum())
                append_vectors(vectors,delta,grads)
                diagnostics.append(dict(method=method,seed=seed,step=step,executed_steps=executed,
                    progress=float(data['reward'][:,:,0].sum(0).mean()*50),**stats))
                if step%config['checkpoint_interval']==0 or step==config['updates']:
                    checkpoint(step);assess(step)
            table(output/f'diagnostics-{method}-seed{seed}.csv',diagnostics)
            table(output/f'evaluation-{method}-seed{seed}.csv',evaluation)
            save_vectors(output/f'vectors-{method}-seed{seed}.npz',vectors)
            change=float((flatten(actor_parameters(policy))-before).norm())
            assert change>0 and str(next(policy.actor.parameters()).device)=='cuda:0'
            records.append(dict(method=method,seed=seed,updates=config['updates'],device='cuda:0',
                actor_change_l2=change,executed_steps=executed,allocated_steps=config['updates']*128*config['environments'],
                update_seconds=update_seconds,seconds=time.perf_counter()-begin))
            write(output/'conditions.json',records);print(json.dumps(records[-1]),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['pilot','paired','train'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--history',type=Path,default=ROOT/'runs/corridor-penalty-retest/retest')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(1);a.output.mkdir(parents=True)
    config=tomllib.loads((HERE/'config.toml').read_text())
    if a.mode=='pilot':config.update(seeds=[0],updates=3)
    start=time.perf_counter()
    run=dict(mode=a.mode,config=config,inputs=inputs(),device='cuda:0',device_name=torch.cuda.get_device_name(0),
             torch_version=torch.__version__,python_version=sys.version)
    write(a.output/'run.json',run)
    if a.mode=='paired':paired(a.output,config,a.history)
    else:train(a.output,config)
    run.update(seconds=time.perf_counter()-start,cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    assert run['cuda_allocated_bytes']>0
    write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():digest(p) for p in a.output.rglob('*')
                                  if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':main()
