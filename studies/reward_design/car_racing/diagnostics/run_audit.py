"""Bounded environment probes and frozen-policy gradient diagnostics; no training."""
import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from gymnasium.envs.box2d.car_dynamics import Car

from rl_lab.algorithms.car_racing_ppo import Policy, collect
from rl_lab.algorithms.car_racing_trajectory import trajectory_advantages
from rl_lab.envs.car_racing_state import CarRacingStateEnvironment


class ProbeEnvironment(CarRacingStateEnvironment):
    """Diagnostic-only starts. Existing environment/training defaults are untouched."""
    def __init__(self, start_fraction=None, initial_speed=0., **kwargs):
        super().__init__(**kwargs)
        self.start_fraction = start_fraction
        self.initial_speed = initial_speed

    def reset(self, seed=None):
        observation = super().reset(seed)
        if self.start_fraction is None:
            return observation
        if not 0 <= self.start_fraction < 1 or self.initial_speed < 0:
            raise ValueError('Invalid diagnostic start')
        arc = self.start_fraction * self.track_length
        index = int(np.searchsorted(self.arc, arc, side='right') - 1)
        ratio = (arc - self.arc[index]) / self.lengths[index]
        position = self.points[index] + ratio * self.edges[index]
        tangent = self.edges[index] / self.lengths[index]
        angle = float(np.arctan2(-tangent[0], tangent[1]))
        self.environment.car.destroy()
        car = Car(self.environment.world, angle, *position)
        self.environment.car = car
        velocity = tangent * self.initial_speed
        car.hull.linearVelocity = tuple(velocity)
        car.hull.angularVelocity = 0.
        for wheel in car.wheels:
            # Car's constructor offsets wheels in world axes. Place all bodies
            # using joint anchors before advancing the world, avoiding impulses.
            wheel.position = car.hull.GetWorldPoint(wheel.joint.GetLocalAnchorA())
            wheel.angle = angle
            wheel.linearVelocity = tuple(velocity)
            wheel.angularVelocity = 0.
            wheel.omega = self.initial_speed / wheel.wheel_rad
        self.environment.world.Step(0., 180, 60)  # establish contacts, no elapsed time
        self.position_on_track, _, _ = self.project(car.hull.position)
        self.progress = 0.
        self.steps = 0
        self.done = False
        self.check_reset(tangent)
        return self.observation()

    def check_reset(self, tangent):
        car = self.environment.car
        error = max(np.linalg.norm(np.asarray(w.joint.anchorA) - w.joint.anchorB) for w in car.wheels)
        velocity_error = max(np.linalg.norm(np.asarray(w.linearVelocity) - car.hull.linearVelocity)
                             for w in car.wheels)
        on_road = any(f.TestPoint(car.hull.position) for tile in self.environment.road for f in tile.fixtures)
        alignment = float(np.asarray(car.hull.GetWorldVector((0, 1))) @ tangent)
        assert error < 1e-4 and velocity_error < 1e-6 and on_road and alignment > .99999
        assert np.isfinite(self.observation()).all()
        self.reset_evidence = {'anchor_error': float(error), 'velocity_error': float(velocity_error),
                               'heading_alignment': alignment, 'on_road': bool(on_road)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale > 1e-20 else None


def run_episode(env, policy=None, action=None, noise=None, rng=None):
    observation = env.reset()
    states, actions, rewards, speeds, deviations, stationary = [], [], [], [], [], []
    latent_noise = None
    while True:
        if policy is not None:
            with torch.no_grad():
                tensor = torch.as_tensor(observation[None], device='cuda')
                distribution = policy.distribution(tensor)
                latent = distribution.mean
                if noise is not None:
                    innovation = rng.normal(size=3)
                    rho = noise
                    latent_noise = innovation if latent_noise is None else rho * latent_noise + np.sqrt(1-rho*rho) * innovation
                    latent = latent + distribution.stddev * torch.as_tensor(latent_noise, device='cuda', dtype=latent.dtype)
                selected = policy.action(latent)[0].cpu().numpy()
        else:
            selected = action
        hull = env.environment.car.hull
        states.append([*hull.position, hull.angle])
        actions.append(np.asarray(selected))
        result = env.step(selected)
        rewards.append([result.reward.objective, result.reward.auxiliary, result.reward.exclusion])
        speeds.append(result.speed)
        deviations.append(result.center_deviation)
        stationary.append(result.stationary)
        observation = result.observation
        if result.terminated or result.truncated:
            break
    g, h, f = np.sum(rewards, axis=0)
    actions = np.asarray(actions)
    return {'progress': env.progress, 'objective': float(g), 'auxiliary': float(h / env.horizon),
            'failure': float(f), 'length': len(rewards), 'stationary_rate': float(np.mean(stationary)),
            'mean_speed': float(np.mean(speeds)), 'center_deviation': float(np.mean(deviations)),
            'mean_gas': float(actions[:, 1].mean()), 'mean_brake': float(actions[:, 2].mean()),
            'gas_brake_overlap': float(np.mean((actions[:, 1] > .1) & (actions[:, 2] > .1)))}, np.asarray(states)


def environment_probes(root, initial, trained, starts):
    results, resets, paths = [], [], {}
    controls = {'stop': np.array([0., 0., 0.]), 'constant_mid': np.array([0., .5, .5]),
                'constant_gas': np.array([0., .5, 0.]), 'initial_policy': None, 'A2_seed0': None}
    # Original reset and longer horizon verify the baseline explanation directly.
    for horizon in (512, 1024):
        for name in ('constant_mid', 'constant_gas', 'initial_policy', 'A2_seed0'):
            env = ProbeEnvironment(horizon=horizon)
            try:
                metrics, path = run_episode(env, initial if name == 'initial_policy' else trained if name == 'A2_seed0' else None,
                                            controls[name])
                results.append({'start': 'original', 'initial_speed': 0., 'horizon': horizon, 'control': name, **metrics})
                paths[f'original_{horizon}_{name}'] = path
                track_length = env.track_length
            finally:
                env.close()
    for fraction in np.arange(starts) / starts:
        for speed in (0., 5.):
            for name, action in controls.items():
                env = ProbeEnvironment(start_fraction=float(fraction), initial_speed=speed)
                try:
                    metrics, path = run_episode(env, initial if name == 'initial_policy' else trained if name == 'A2_seed0' else None, action)
                    results.append({'start': float(fraction), 'initial_speed': speed, 'horizon': 512, 'control': name, **metrics})
                    resets.append({'start': float(fraction), 'initial_speed': speed, 'control': name, **env.reset_evidence})
                    paths[f'start_{fraction}_{speed}_{name}'] = path
                finally:
                    env.close()
    # Paired innovations, same marginal Gaussian std; one seed/start is exploratory.
    for fraction in np.arange(starts) / starts:
        for rho in (0., .9):
            env = ProbeEnvironment(start_fraction=float(fraction))
            try:
                metrics, _ = run_episode(env, initial, noise=rho, rng=np.random.default_rng(32000 + int(fraction * starts)))
                results.append({'start': float(fraction), 'initial_speed': 0., 'horizon': 512,
                                'control': 'iid_noise' if rho == 0 else 'AR09_noise', **metrics})
            finally:
                env.close()
    write_csv(root / 'data/environment_probes.csv', results)
    write_csv(root / 'data/reset_checks.csv', resets)
    np.savez_compressed(root / 'data/paths.npz', **paths)
    return results, track_length


def vector_grad(policy, observations, latents):
    parameters = [*policy.actor.parameters(), policy.log_std]
    gradients = []
    for observation, latent in zip(observations, latents):
        logs = policy.log_probability(torch.as_tensor(np.asarray(observation), device='cuda'),
                                      torch.as_tensor(np.asarray(latent), device='cuda'))
        parts = torch.autograd.grad(logs.sum(), parameters)
        gradients.append(torch.cat([p.flatten() for p in parts]).detach().cpu().numpy().astype(float))
    return np.stack(gradients)


def gradient_probes(root, policy, boundaries, cohorts, cohort_size):
    before = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    rows, metrics_rows, vectors, scores_all = [], [], {}, []
    cohort_gradients = {}
    for cohort in range(cohorts):
        torch.manual_seed(41000 + cohort)
        torch.cuda.manual_seed_all(41000 + cohort)
        envs = [CarRacingStateEnvironment() for _ in range(cohort_size)]
        try:
            episodes, used = collect(policy, envs, 512 * cohort_size)
        finally:
            for env in envs:
                env.close()
        assert len(episodes) == cohort_size and all(not e.budget_cutoff for e in episodes)
        scores = vector_grad(policy, [e.observations for e in episodes], [e.latents for e in episodes])
        scores_all.append(scores)
        metrics = [e.metrics(512) for e in episodes]
        for index, metric in enumerate(metrics):
            metrics_rows.append({'cohort': cohort, 'episode': index, **metric})
        g = np.asarray([m['objective'] for m in metrics])
        h = np.asarray([m['auxiliary_reward'] for m in metrics])
        f = np.asarray([m['failure_rate'] for m in metrics])
        gradients = {'G_raw': g @ scores / cohort_size, 'H_raw': h @ scores / cohort_size,
                     'F_raw': -f @ scores / cohort_size, 'mean_score': scores.mean(0)}
        for method in ('R0', 'R1', 'R2', 'R3'):
            _, advantage, details = trajectory_advantages(episodes, method, 2., 5., 512, boundaries)
            gradients[method] = advantage @ scores / cohort_size
            _, signal_h, _ = trajectory_advantages(episodes, method, 1., 0., 512, boundaries)
            _, signal_g, _ = trajectory_advantages(episodes, method, 0., 0., 512, boundaries)
            _, signal_f, _ = trajectory_advantages(episodes, method, 0., 1., 512, boundaries)
            gradients['H_' + method] = (signal_h - signal_g) @ scores / cohort_size
            gradients['F_' + method] = (signal_f - signal_g) @ scores / cohort_size
            if method == 'R0':
                gradients['R0_mean_term'] = advantage.mean() * scores.mean(0)
                gradients['R0_centered_term'] = (advantage - advantage.mean()) @ scores / cohort_size
                assert np.allclose(gradients['R0'], gradients['R0_mean_term'] + gradients['R0_centered_term'])
        # Entropy is a separate, reproducibly sampled common regularizer.
        torch.manual_seed(51000 + cohort)
        observations = torch.as_tensor(np.concatenate([e.observations for e in episodes]), device='cuda')
        parts = torch.autograd.grad(.01 * policy.entropy(observations).mean(), [*policy.actor.parameters(), policy.log_std])
        gradients['entropy_001'] = torch.cat([p.flatten() for p in parts]).detach().cpu().numpy().astype(float)
        for method in ('R0', 'R1', 'R2', 'R3'):
            gradients[method + '_with_entropy'] = gradients[method] + gradients['entropy_001']
        for name, gradient in gradients.items():
            rows.append({'cohort': cohort, 'signal': name, 'steps': used, 'episodes': cohort_size,
                         'norm': float(np.linalg.norm(gradient)),
                         'cosine_with_G_raw': cosine(gradients['G_raw'], gradient),
                         'failure_episodes': int(f.sum())})
            cohort_gradients.setdefault(name, []).append(gradient)
            vectors[f'{cohort}_{name}'] = gradient
        print(f'gradient cohort {cohort + 1}/{cohorts}: {used} steps, failures={int(f.sum())}', flush=True)
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())
    write_csv(root / 'data/gradient_components.csv', rows)
    write_csv(root / 'data/frozen_policy_episodes.csv', metrics_rows)
    np.savez_compressed(root / 'data/gradient_vectors.npz', **vectors)
    np.savez_compressed(root / 'data/trajectory_scores.npz', **{str(i): s for i, s in enumerate(scores_all)})
    variance = []
    for name, parts in cohort_gradients.items():
        values = np.stack(parts)
        mean = values.mean(0)
        variance.append({'signal': name, 'cohorts': cohorts, 'mean_gradient_norm': float(np.linalg.norm(mean)),
                         'mean_norm': float(np.linalg.norm(values, axis=1).mean()),
                         'covariance_trace': float(np.sum((values - mean) ** 2) / (cohorts - 1)) if cohorts > 1 else None,
                         'cosine_with_mean_G_raw': cosine(np.mean(cohort_gradients['G_raw'], axis=0), mean)})
    write_csv(root / 'data/gradient_variance.csv', variance)
    # Cloned, equal-norm reward-gradient updates. Original weights remain frozen.
    updates = []
    for name in ('unchanged', 'R0', 'R1', 'R2', 'R3'):
        clone = copy.deepcopy(policy)
        delta_norm = 0.
        if name != 'unchanged':
            direction = np.mean(cohort_gradients[name], axis=0)
            direction = direction * (.001 / max(np.linalg.norm(direction), 1e-30))
            offset = 0
            with torch.no_grad():
                for parameter in [*clone.actor.parameters(), clone.log_std]:
                    size = parameter.numel()
                    parameter.add_(torch.as_tensor(direction[offset:offset + size], device='cuda', dtype=parameter.dtype).reshape(parameter.shape))
                    offset += size
            delta_norm = float(np.sqrt(sum(float((clone.state_dict()[key] - value).square().sum())
                                           for key, value in before.items())))
            assert delta_norm > 0
        env = ProbeEnvironment()
        try:
            result, _ = run_episode(env, clone)
            updates.append({'signal': name, 'requested_parameter_step_norm': .001 if name != 'unchanged' else 0.,
                            'actual_parameter_step_norm': delta_norm, **result})
        finally:
            env.close()
    write_csv(root / 'data/one_step_cuda.csv', updates)
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())
    return variance, metrics_rows, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--starts', type=int, default=8)
    parser.add_argument('--cohorts', type=int, default=4)
    parser.add_argument('--cohort-size', type=int, default=32)
    parser.add_argument('--skip-environment', action='store_true')
    parser.add_argument('--skip-gradients', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.starts <= 16 or args.cohorts < 1 or not 2 <= args.cohort_size <= 32:
        parser.error('Invalid bounded diagnostic counts')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for neural-policy diagnostics; no CPU fallback')
    torch.set_num_threads(1)
    start = time.perf_counter()
    root = args.output
    (root / 'data').mkdir(parents=True, exist_ok=True)
    repo = next(p for p in Path(__file__).resolve().parents if (p / 'lab/pyproject.toml').is_file())
    torch.manual_seed(0)
    initial = Policy().to('cuda')
    checkpoint_path = repo / 'runs/car-racing-remaining/phase2/jobs/A2/A2/seed-0/checkpoint.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    trained = Policy().to('cuda')
    trained.load_state_dict(checkpoint['policy'])
    frozen_path = repo / 'runs/car-racing-remaining/phase3/combined/jobs/R0/R0/seed-0/checkpoint.pt'
    frozen = torch.load(frozen_path, map_location='cpu', weights_only=True)
    policy = Policy().to('cuda')
    policy.load_state_dict(frozen['policy'])
    input_hashes = {str(p.relative_to(repo)).replace('\\', '/'): digest(p) for p in (
        Path(__file__).resolve(), checkpoint_path, frozen_path,
        repo / 'lab/src/rl_lab/envs/car_racing_state.py',
        repo / 'lab/src/rl_lab/algorithms/car_racing_ppo.py',
        repo / 'lab/src/rl_lab/algorithms/car_racing_trajectory.py')}
    results, variance, episodes, updates = [], [], [], []
    length = None
    if not args.skip_environment:
        results, length = environment_probes(root, initial, trained, args.starts)
    if not args.skip_gradients:
        variance, episodes, updates = gradient_probes(root, policy, frozen['boundaries'], args.cohorts, args.cohort_size)
    for key, expected in input_hashes.items():
        assert digest(repo / key) == expected
    run = {'complete': True, 'training': False, 'device': str(next(policy.parameters()).device),
           'gpu': torch.cuda.get_device_name(0), 'allocated_bytes': torch.cuda.memory_allocated(),
           'elapsed_seconds': time.perf_counter() - start, 'starts': args.starts,
           'cohorts': args.cohorts, 'cohort_size': args.cohort_size,
           'environment_rows': len(results), 'gradient_episodes': len(episodes),
           'frozen_policy': 'combined/R0/seed-0/final', 'parameter_order': [name for name, _ in policy.actor.named_parameters()] + ['log_std'],
           'track_length': length, 'source_sha256': input_hashes, 'one_step_clone_updates': len(updates) - 1 if updates else 0,
           'torch_version': torch.__version__, 'numpy_version': np.__version__,
           'limitations': ['One frozen policy and four small cohorts do not establish a general variance explanation.',
                           'New start resets are diagnostic-only, not integrated into training.',
                           'No optimizer state is reused; one-step reward-gradient clones use equal parameter norms.',
                           'Temporal exploration comparison is one seed per start, not a trained-policy comparison.']}
    (root / 'data/run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {'complete': True, 'training': False, 'sha256': {str(p.relative_to(root)).replace('\\', '/'): digest(p)
                 for p in sorted((root / 'data').iterdir()) if p.is_file()}}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(run, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
