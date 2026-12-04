"""Penalty gate, then eligible comparisons; all historical inputs stay unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import tomllib
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
from studies.reward_design.risky_corridor.learning_diagnostics.learner import DiagnosticPolicy, collect
from studies.reward_design.risky_corridor.learning_diagnostics.run_experiment import evaluate, seed_training_rng, table, write
from studies.reward_design.risky_corridor.penalty_retest.learner import update
from rl_lab.envs.risky_corridor import RiskyCorridor


def inputs():
    paths = [HERE/'run_experiment.py', HERE/'learner.py', HERE/'config.toml',
             ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/learner.py',
             ROOT/'studies/reward_design/risky_corridor/learning_diagnostics/run_experiment.py',
             ROOT/'lab/src/rl_lab/envs/risky_corridor.py', ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--methods', nargs='+', required=True, choices=['R0','R1','PPO_standard','R2','R3','R4'])
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--baseline', type=Path, default=ROOT/'runs/corridor-learning-diagnostics/train')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; CPU fallback prohibited')
    a.output.mkdir(parents=True)
    torch.set_num_threads(1)
    config = tomllib.loads((HERE/'config.toml').read_text())
    if a.pilot:
        config.update(seeds=[0], updates=3)
    started = time.perf_counter()
    run = dict(config=config, inputs=inputs(), methods=a.methods, device='cuda:0',
               torch_version=torch.__version__, python_version=sys.version, device_name=torch.cuda.get_device_name(0),
               conditions=[])
    write(a.output/'run.json', run)
    for seed in config['seeds']:
        for method in a.methods:
            begin = time.perf_counter()
            torch.manual_seed(seed)
            policy = DiagnosticPolicy(config['critic_time']).to('cuda:0')
            before = torch.cat([v.detach().flatten() for v in policy.actor.parameters()]).clone()
            optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
            env = RiskyCorridor(config['environments'], 'cuda:0', seed+1000)
            seed_training_rng(policy, seed, config['evaluation_environments'])
            executed, dual = 0, 0.
            diagnostics, evaluations = [], []
            def checkpoint(step):
                path = a.output/f'checkpoints/{method}-seed{seed}-step{step}.npz'
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **{k:v.detach().cpu().numpy() for k,v in policy.state_dict().items()})
            def assess(step):
                for noise in [0., 1.]:
                    evaluations.append(dict(method=method, seed=seed, step=step, noise=noise,
                        **evaluate(policy, config['evaluation_environments'], seed+10000, noise=noise)))
            checkpoint(0)
            assess(0)
            for step in range(1, config['updates']+1):
                data = collect(policy, env)
                executed += int(data['active'].sum())
                stats, dual = update(policy, optimizer, data, method, config, dual)
                fail = data['reward'][:, :, 2].sum(0)
                diagnostics.append(dict(method=method, seed=seed, step=step, executed_steps=executed,
                    progress=float(data['reward'][:, :, 0].sum(0).mean()*50),
                    failures=int(fail.sum()), successful_episodes=int((fail==0).sum()), **stats))
                if step%config['checkpoint_interval']==0 or step==config['updates']:
                    checkpoint(step)
                    assess(step)
            probes = []
            for speed in [1.,2.,3.,4.5]:
                for noise in [0.,1.]:
                    probes.append(dict(method=method, seed=seed, body_speed=speed, noise=noise,
                        **evaluate(policy, config['evaluation_environments'], seed+40000, noise=noise, fixed_speed=speed)))
            table(a.output/f'diagnostics-{method}-seed{seed}.csv', diagnostics)
            table(a.output/f'evaluation-{method}-seed{seed}.csv', evaluations)
            table(a.output/f'probes-{method}-seed{seed}.csv', probes)
            after = torch.cat([v.detach().flatten() for v in policy.actor.parameters()])
            change = float((after-before).norm())
            assert change>0 and str(after.device)=='cuda:0'
            record = dict(method=method, seed=seed, updates=config['updates'], device=str(after.device),
                          actor_change_l2=change, executed_steps=executed,
                          allocated_steps=config['updates']*128*config['environments'], seconds=time.perf_counter()-begin)
            run['conditions'].append(record)
            write(a.output/'run.json',run)
            print(json.dumps(record),flush=True)
    baseline_probes=[]
    run['baseline_checkpoint_inputs']={}
    for seed in config['seeds']:
        path=a.baseline/f'checkpoints/P01-seed{seed}-step120.npz'
        saved=np.load(path,allow_pickle=False)
        policy=DiagnosticPolicy(True).to('cuda:0')
        policy.load_state_dict({k:torch.as_tensor(saved[k],device='cuda:0') for k in saved.files})
        run['baseline_checkpoint_inputs'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for speed in [1.,2.,3.,4.5]:
            for noise in [0.,1.]:
                baseline_probes.append(dict(method='R0',seed=seed,body_speed=speed,noise=noise,
                    **evaluate(policy,config['evaluation_environments'],seed+40000,noise=noise,fixed_speed=speed)))
    table(a.output/'baseline-probes.csv',baseline_probes)
    run.update(seconds=time.perf_counter()-started, cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    assert run['cuda_allocated_bytes']>0
    write(a.output/'run.json',run)
    write(a.output/'manifest.json',{p.relative_to(a.output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in a.output.rglob('*') if p.is_file() and p.name!='manifest.json'})


if __name__=='__main__':
    main()
