"""Train on fixed-course curve starts; preserve all historical experiment code."""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy, collect, prepare_batch, update
from rl_lab.algorithms.car_racing_trajectory import trajectory_advantages


STUDY = Path(__file__).resolve().parent
REPO = next(p for p in STUDY.parents if (p / 'lab/pyproject.toml').is_file())
spec = importlib.util.spec_from_file_location('curve_probe', STUDY.parent / 'diagnostics/run_audit.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class CurveEnvironment(probe.ProbeEnvironment):
    """Use the audited full-body reset; only the objective's scale is changed."""
    def step(self, action):
        result = super().step(action)
        return replace(result, reward=replace(result.reward, objective=result.progress / 100.))


def json_write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def append_csv(path, rows):
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def evaluate(policy, starts, label):
    records = []
    for start in starts:
        env = CurveEnvironment(start_fraction=start)
        try:
            result, _ = probe.run_episode(env, policy)
            records.append({'evaluation': label, 'start': start, **result})
        finally:
            env.close()
    return records


def trajectory_update(policy, optimizer, episodes, starts, method, penalty, boundaries, entropy_coef):
    n = len(episodes)
    eligible = np.array([not e.budget_cutoff for e in episodes])
    chosen = np.flatnonzero(eligible)
    if not len(chosen):
        return {'actor_grad_norm': 0., 'policy_kl': 0., 'advantage_std': 0., 'eligible_episodes': 0}
    selected = [episodes[i] for i in chosen]
    g = np.array([e.metrics(512)['objective'] for e in selected])
    f = np.array([e.metrics(512)['failure_rate'] for e in selected])
    signal = g - (g.sum() - g) / (len(g) - 1) if len(g) > 1 else np.zeros(len(g))
    failure_signal = -f.copy()
    if method in ('R1', 'R2', 'R3'):
        # S0 is a pre-action nuisance condition. All corrected controls compare
        # within S0; only R2/R3 additionally condition on realized speed.
        failure_signal = np.zeros(len(g))
        labels = np.array(starts)[chosen]
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            subset = [selected[i] for i in members]
            _, joint, _ = trajectory_advantages(subset, method, 0., 1., 512, boundaries)
            _, objective, _ = trajectory_advantages(subset, method, 0., 0., 512, boundaries)
            failure_signal[members] = joint - objective
    signal += penalty * failure_signal
    device = next(policy.parameters()).device
    observations = torch.as_tensor(np.concatenate([e.observations for e in selected]), device=device)
    latents = torch.as_tensor(np.concatenate([e.latents for e in selected]), device=device)
    lengths = [len(e.rewards) for e in selected]
    logs = policy.log_probability(observations, latents)
    summed = torch.stack([p.sum() for p in logs.split(lengths)])
    loss = -(summed * torch.as_tensor(signal, device=device, dtype=logs.dtype)).mean()
    if entropy_coef:
        loss -= entropy_coef * policy.entropy(observations).mean()
    optimizer.zero_grad()
    loss.backward()
    actor = [*policy.actor.parameters(), policy.log_std]
    norm = float(np.sqrt(sum(float(p.grad.square().sum()) for p in actor if p.grad is not None)))
    if not np.isfinite(norm):
        raise FloatingPointError('Nonfinite actor gradient')
    optimizer.step()
    with torch.no_grad():
        ratio = policy.log_probability(observations, latents) - logs.detach()
        kl = float((ratio.exp() - 1 - ratio).mean())
    return {'actor_grad_norm': norm, 'policy_kl': kl, 'advantage_std': float(signal.std()),
            'eligible_episodes': len(selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learner', choices=('ppo', 'trajectory'), default='ppo')
    parser.add_argument('--method', choices=('G', 'F', 'R0', 'R1', 'R2', 'R3'), default='G')
    parser.add_argument('--penalty', type=float, default=5.)
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--minibatch', type=int, default=1024)
    parser.add_argument('--entropy', type=float, default=.01)
    parser.add_argument('--boundaries', type=float, nargs=2, default=[1., 5.])
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.num_envs < 2 or args.num_envs % 2 or args.minibatch < 1 or args.epochs < 1:
        parser.error('Invalid budgets or batching')
    if args.learner == 'ppo' and args.method not in ('G', 'F'):
        parser.error('PPO controls are G or F; relative estimators require trajectory learner')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; refusing CPU fallback')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    policy = Policy().to('cuda')
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    starts = [.125, .875] * (args.num_envs // 2)
    evaluation_starts = [.125, .875]
    protocol = {k: v for k, v in vars(args).items() if k not in ('output', 'resume', 'steps')}
    protocol.update(track_seed=42, horizon=512, objective_distance=100., alpha=0.,
                    train_starts=[.125, .875], evaluation_starts=evaluation_starts,
                    learning_rate=3e-4, gamma=1., gae_lambda=.95, clip=.2, action_dim=3)
    inputs = {str(p.relative_to(REPO)).replace('\\', '/'): probe.digest(p) for p in (
        Path(__file__).resolve(), STUDY.parent / 'diagnostics/run_audit.py',
        REPO / 'lab/src/rl_lab/algorithms/car_racing_ppo.py',
        REPO / 'lab/src/rl_lab/algorithms/car_racing_trajectory.py',
        REPO / 'lab/src/rl_lab/envs/car_racing_state.py')}
    steps, iteration, updates, consumed, elapsed_before = 0, 0, 0, 0, 0.
    if args.resume:
        saved = torch.load(root / 'checkpoint.pt', map_location='cpu', weights_only=True)
        if saved['protocol'] != protocol or saved['source_sha256'] != inputs:
            raise ValueError('Resume protocol or learning source mismatch')
        policy.load_state_dict(saved['policy'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        steps, iteration, updates, elapsed_before = saved['steps'], saved['iteration'], saved['updates'], saved['elapsed_seconds']
        if steps >= args.steps:
            if steps == args.steps and (root / 'summary.json').exists():
                print(f'Already complete: {root}', flush=True)
                return
            raise ValueError('Requested budget must exceed saved checkpoint steps')
    elif (root / 'checkpoint.pt').exists():
        raise ValueError('Use --resume or a new output directory')
    else:
        initial = evaluate(policy, evaluation_starts, 'initial')
        constants = []
        for start in evaluation_starts:
            for name, action in [('constant_mid', [0., .5, .5]), ('neutral', [0., 0., 0.])]:
                env = CurveEnvironment(start_fraction=start)
                try:
                    result, _ = probe.run_episode(env, action=np.array(action))
                    constants.append({'evaluation': name, 'start': start, **result})
                finally:
                    env.close()
        append_csv(root / 'evaluation.csv', [{'steps': 0, **r} for r in initial + constants])
        json_write(root / 'protocol.json', {'protocol': protocol, 'source_sha256': inputs})
    start_time = time.perf_counter()
    envs = [CurveEnvironment(start_fraction=s) for s in starts]
    before = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    prior_eval = steps
    last_diagnostics = {}
    try:
        while steps < args.steps:
            episodes, used = collect(policy, envs, args.steps - steps)
            diagnostics = {}
            penalty = 0. if args.method == 'G' else args.penalty
            if args.learner == 'ppo':
                batch, _ = prepare_batch(episodes, 'A' if penalty == 0 else 'F', 0., penalty, 512, args.boundaries, .95)
                update(policy, optimizer, batch, args.epochs, args.minibatch, .2,
                       diagnostics=diagnostics, entropy_coef=args.entropy)
            else:
                diagnostics = trajectory_update(policy, optimizer, episodes, starts, args.method,
                                                penalty, args.boundaries, args.entropy)
            steps += used
            iteration += 1
            updates += 1
            consumed += used
            elapsed = elapsed_before + time.perf_counter() - start_time
            metrics = [e.metrics(512) for e in episodes]
            append_csv(root / 'episodes.csv', [{'steps': steps, 'iteration': iteration, 'start': starts[i], **m}
                                             for i, m in enumerate(metrics)])
            last_diagnostics = {'steps': steps, 'iteration': iteration, **diagnostics}
            append_csv(root / 'diagnostics.csv', [last_diagnostics])
            checkpoint = {'policy': policy.state_dict(), 'optimizer': optimizer.state_dict(),
                          'protocol': protocol, 'source_sha256': inputs, 'steps': steps,
                          'iteration': iteration, 'updates': updates, 'elapsed_seconds': elapsed,
                          'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
            torch.save(checkpoint, root / 'checkpoint.tmp')
            (root / 'checkpoint.tmp').replace(root / 'checkpoint.pt')
            status = {'complete': False, 'steps': steps, 'target_steps': args.steps,
                      'device': str(next(policy.parameters()).device), 'elapsed_seconds': elapsed,
                      'steps_per_second': consumed / (time.perf_counter() - start_time),
                      'iteration': iteration, 'mean_training_progress': float(np.mean([m['progress'] for m in metrics]))}
            json_write(root / 'status.json', status)
            if steps - prior_eval >= 25_000 or steps == args.steps:
                records = evaluate(policy, evaluation_starts, 'current')
                append_csv(root / 'evaluation.csv', [{'steps': steps, **r} for r in records])
                print(f'seed={args.seed} {args.learner}/{args.method} steps={steps} progress={[round(r["progress"], 3) for r in records]}', flush=True)
                prior_eval = steps
    finally:
        for env in envs:
            env.close()
    evaluation = evaluate(policy, evaluation_starts, 'final')
    holdout = evaluate(policy, [.25, .375, .5, .625, .75], 'holdout')
    append_csv(root / 'evaluation.csv', [{'steps': steps, **r} for r in evaluation + holdout])
    actor_change = float(np.sqrt(sum(float((policy.state_dict()[name] - value).square().sum())
                                    for name, value in before.items() if not name.startswith('critic'))))
    assert actor_change > 0 and steps == args.steps
    with (root / 'episodes.csv').open(newline='', encoding='utf-8') as file:
        recorded = list(csv.DictReader(file))
    assert sum(int(float(r['length'])) for r in recorded) == steps
    assert all(probe.digest(REPO / path) == digest for path, digest in inputs.items())
    summary = {'complete': True, 'device': str(next(policy.parameters()).device),
               'gpu': torch.cuda.get_device_name(0), 'allocated_bytes': torch.cuda.memory_allocated(),
               'steps': steps, 'updates': updates, 'actor_change_L2_this_execution': actor_change,
               'elapsed_seconds': elapsed_before + time.perf_counter() - start_time,
               'protocol': protocol, 'source_sha256': inputs, 'final': evaluation, 'holdout': holdout,
               'training_failures': sum(float(r['failure_rate']) for r in recorded),
               'cutoff_episodes': sum(r['budget_cutoff'] == 'True' for r in recorded),
               'last_diagnostics': last_diagnostics}
    json_write(root / 'summary.json', summary)
    json_write(root / 'status.json', {k: v for k, v in summary.items() if k not in ('source_sha256', 'last_diagnostics')})
    json_write(root / 'manifest.json', {'complete': True, 'sha256': {p.name: probe.digest(p) for p in root.iterdir()
                                                                if p.is_file() and p.name != 'manifest.json'}})
    print(json.dumps({k: summary[k] for k in ('steps', 'updates', 'elapsed_seconds', 'actor_change_L2_this_execution', 'final')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
