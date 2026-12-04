"""Interventions, paired acceleration returns and R0 credit-assignment ablations."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import tomllib
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
from learner import DiagnosticPolicy, collect, update
from rl_lab.algorithms.risky_corridor_ppo import Policy
from rl_lab.envs.risky_corridor import RiskyCorridor


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_inputs():
    files = [HERE/'run_experiment.py', HERE/'learner.py', HERE/'config.toml',
             ROOT/'lab/src/rl_lab/envs/risky_corridor.py',
             ROOT/'lab/src/rl_lab/algorithms/risky_corridor_ppo.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def load_saved(archive, method, seed, step, verified):
    name = f'studies/reward_design/risky_corridor/gate/checkpoints/{method}-seed{seed}-step{step}.npz'
    raw = archive.read(name)
    catalog = {r['path']: r for r in json.loads(archive.read('artifacts.json'))['files']}
    assert hashlib.sha256(raw).hexdigest() == catalog[name]['sha256']
    verified[name] = catalog[name]['sha256']
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    policy = Policy().to('cuda:0')
    policy.load_state_dict({k: torch.as_tensor(values[k], device='cuda:0') for k in values.files})
    return policy


@torch.no_grad()
def evaluate(policy, count, seed, intervention='D0', noise=0., fixed_speed=None):
    env = RiskyCorridor(count, 'cuda:0', seed)
    obs = env.reset()
    if fixed_speed is not None:
        env.v.fill_(fixed_speed)
        obs = env.observation()
    generator = torch.Generator(device='cuda:0').manual_seed(seed+900000)
    total = torch.zeros(count, 3, device='cuda:0')
    length = torch.zeros(count, device='cuda:0')
    stationary = length.clone()
    for _ in range(env.horizon):
        dist = policy.distribution(obs)
        latent = dist.mean + noise*dist.stddev*torch.randn(dist.mean.shape, device='cuda:0', generator=generator)
        action = latent.tanh()
        if intervention in ['D1', 'D3']:
            action[:, 0] = 1.
        if intervention in ['D2', 'D3']:
            action[:, 1] = env.controller()[:, 1]
        if fixed_speed is not None:
            action[:, 0] = 0.
        obs, reward, info = env.step(action)
        total += reward
        length += info['active']
        stationary += info['stationary']
        if fixed_speed is not None:
            assert torch.allclose(env.v, torch.full_like(env.v, fixed_speed))
    out = dict(progress=total[:, 0]*50, failure=total[:, 2],
               stationary=stationary/length.clamp_min(1), speed=total[:, 0]*500/length.clamp_min(1))
    result = {key: float(val.mean()) for key, val in out.items()}
    result['curve_progress'] = float(out['progress'][env.course != 0].mean())
    return result


@torch.no_grad()
def acceleration_values(policy, seed, speed, remaining, noise, replicates):
    # Five canonical centerline states; same continuation noise across 12 first actions.
    base = replicates*5
    grid = torch.linspace(-1, 1, 11, device='cuda:0')
    env = RiskyCorridor(base*12, 'cuda:0', seed)
    env.reset(randomize=False)
    env.v.fill_(speed)
    env.t = env.horizon-remaining
    env._geometry()
    obs = env.observation()
    generator = torch.Generator(device='cuda:0').manual_seed(seed+700000)
    total = torch.zeros(base*12, device='cuda:0')
    failure = total.clone()
    for t in range(remaining):
        dist = policy.distribution(obs)
        common = torch.randn((base, 2), device='cuda:0', generator=generator).repeat(12, 1)
        action = (dist.mean+noise*dist.stddev*common).tanh()
        if t == 0:
            action[:base*11, 0] = grid.repeat_interleave(base)
        obs, reward, _ = env.step(action)
        total += reward[:, 0]
        failure += reward[:, 2]
    total = total.reshape(12, replicates, 5)
    failure = failure.reshape(12, replicates, 5)
    result = []
    for i in range(12):
        for course in range(5):
            vals = total[i, :, course]
            paired = vals-total[11, :, course]
            result.append(dict(acceleration_index=i, first_acceleration=float(grid[i]) if i < 11 else 'policy',
                               course=course, objective_return=float(vals.mean()),
                               paired_improvement=float(paired.mean()),
                               paired_se=float(paired.std(unbiased=True)/np.sqrt(replicates)),
                               failure_rate=float(failure[i, :, course].mean())))
    return result


def diagnose(archive_path, output, config):
    verified, interventions, probes, q = {}, [], [], []
    with zipfile.ZipFile(archive_path) as archive:
        for method in ['R0', 'R1']:
            for seed in config['seeds']:
                for step in [0, 120]:
                    policy = load_saved(archive, method, seed, step, verified)
                    identity = dict(method=method, seed=seed, checkpoint=step)
                    for noise in [0., 1.]:
                        for intervention in ['D0', 'D1', 'D2', 'D3']:
                            result = evaluate(policy, config['evaluation_environments'], seed+10000, intervention, noise)
                            interventions.append(dict(**identity, intervention=intervention, noise=noise, **result))
                    for speed in config['probe_speeds']:
                        for noise in config['noise_scales']:
                            result = evaluate(policy, config['evaluation_environments'], seed+40000, noise=noise, fixed_speed=speed)
                            probes.append(dict(**identity, body_speed=speed, noise=noise, **result))
                    for speed in config['q_speeds']:
                        for remaining in config['q_remaining']:
                            for noise in [0., 1.]:
                                rows = acceleration_values(policy, seed+60000, speed, remaining, noise, config['q_replicates'])
                                q.extend(dict(**identity, body_speed=speed, remaining=remaining, noise=noise, **row) for row in rows)
                    print(json.dumps(dict(stage='diagnose', **identity)), flush=True)
    table(output/'interventions.csv', interventions)
    table(output/'noise_probes.csv', probes)
    table(output/'acceleration_values.csv', q)
    write(output/'checkpoint_inputs.json', verified)


def seed_training_rng(policy, seed, count):
    # Historical assess(0) finishes with 128 Normal.sample calls on count x 2.
    # Its final mode resets the global RNG to seed+20000. Preserve that state.
    torch.manual_seed(seed+20000)
    with torch.no_grad():
        obs = torch.zeros(count, 9, device='cuda:0')
        for _ in range(128):
            policy.distribution(obs).sample()


def train(output, config, arms):
    records = []
    for arm in arms:
        use_time = arm in ['P01', 'P11']
        gae_lambda = 1. if arm in ['P10', 'P11'] else .95
        for seed in config['seeds']:
            started = time.perf_counter()
            torch.manual_seed(seed)
            policy = DiagnosticPolicy(use_time).to('cuda:0')
            before = torch.cat([p.detach().flatten() for p in policy.actor.parameters()]).clone()
            optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'])
            env = RiskyCorridor(config['environments'], 'cuda:0', seed+1000)
            seed_training_rng(policy, seed, config['evaluation_environments'])
            diagnostics, evaluations = [], []
            executed = 0
            initial_path = output/f'checkpoints/{arm}-seed{seed}-step0.npz'
            initial_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(initial_path, **{k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()})
            for noise in [0., 1.]:
                evaluations.append(dict(arm=arm, seed=seed, step=0, noise=noise,
                                        **evaluate(policy, config['evaluation_environments'], seed+10000, noise=noise)))
            for step in range(1, config['updates']+1):
                data = collect(policy, env)
                executed += int(data['active'].sum())
                row = update(policy, optimizer, data, gae_lambda, config['epochs'])
                diagnostics.append(dict(arm=arm, seed=seed, step=step, executed_steps=executed,
                                        progress=float(data['reward'][:, :, 0].sum(0).mean()*50),
                                        failure=float(data['reward'][:, :, 2].sum(0).mean()), **row))
                if step % config['checkpoint_interval'] == 0 or step == config['updates']:
                    path = output/f'checkpoints/{arm}-seed{seed}-step{step}.npz'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()})
                    for noise in [0., 1.]:
                        evaluations.append(dict(arm=arm, seed=seed, step=step, noise=noise,
                                                **evaluate(policy, config['evaluation_environments'], seed+10000, noise=noise)))
            after = torch.cat([p.detach().flatten() for p in policy.actor.parameters()])
            change = float((after-before).norm())
            assert change > 0 and str(after.device) == 'cuda:0'
            table(output/f'diagnostics-{arm}-seed{seed}.csv', diagnostics)
            table(output/f'evaluation-{arm}-seed{seed}.csv', evaluations)
            records.append(dict(arm=arm, seed=seed, updates=config['updates'], device=str(after.device),
                                actor_change_l2=change, executed_steps=executed,
                                allocated_steps=config['updates']*128*config['environments'],
                                seconds=time.perf_counter()-started))
            write(output/'training.json', records)
            print(json.dumps(records[-1]), flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['pilot', 'diagnose', 'train'], required=True)
    p.add_argument('--include-baseline', action='store_true', help='Re-run P00 when platform changes prevent baseline reuse')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    config = tomllib.loads((HERE/'config.toml').read_text())
    if a.mode == 'pilot':
        config.update(seeds=[0], updates=3)
    started = time.perf_counter()
    run = dict(config=config, inputs=source_inputs(), mode=a.mode, device='cuda:0',
               device_name=torch.cuda.get_device_name(0), torch_version=torch.__version__)
    write(a.output/'run.json', run)
    if a.mode == 'diagnose':
        if a.archive is None:
            raise ValueError('An external archive is required')
        diagnose(a.archive, a.output, config)
    else:
        arms = ['P00', 'P01', 'P10', 'P11'] if a.include_baseline else ['P01', 'P10', 'P11']
        train(a.output, config, ['P11'] if a.mode == 'pilot' else arms)
    run.update(seconds=time.perf_counter()-started, cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    assert run['cuda_allocated_bytes'] > 0
    write(a.output/'run.json', run)
    write(a.output/'manifest.json', {p.relative_to(a.output).as_posix(): digest(p)
                                  for p in a.output.rglob('*') if p.is_file() and p.name != 'manifest.json'})


if __name__ == '__main__':
    main()
