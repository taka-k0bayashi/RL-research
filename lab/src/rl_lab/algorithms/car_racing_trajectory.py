"""One on-policy trajectory policy-gradient update per completed cohort.

No GAE, critic loss, importance ratios, PPO clipping, advantage normalization,
or per-trajectory length normalization. Conditional baselines are empirical,
post-outcome comparisons; they are not claimed to be unbiased state baselines.
"""
import numpy as np
import torch


def trajectory_advantages(episodes, method, alpha, penalty, horizon, boundaries, neighbors=7):
    if method not in {"RG", "R0", "R1", "R2", "R3"}:
        raise ValueError(f"Unknown trajectory method: {method}")
    eligible = np.asarray([i for i, episode in enumerate(episodes) if not episode.budget_cutoff], dtype=int)
    if not len(eligible):
        details = {name: 0. for name in (
            "eligible_episodes", "advantage_std", "advantage_mean", "objective_advantage_std",
            "auxiliary_residual_std", "failure_residual_std", "auxiliary_residual_mean", "failure_residual_mean",
            "neighbor_distance_mean", "neighbor_distance_max", "comparison_count_mean", "singleton_fraction")}
        details["cutoff_episodes"] = float(len(episodes))
        return eligible, np.empty(0), details
    metrics = [episodes[i].metrics(horizon) for i in eligible]
    g = np.asarray([m["objective"] for m in metrics])
    h = np.asarray([m["auxiliary_reward"] for m in metrics])
    f = np.asarray([m["failure_rate"] for m in metrics])
    x = np.asarray([m["mean_speed"] for m in metrics])
    n = len(metrics)
    adv_g = g - (g.sum() - g) / (n - 1) if n > 1 else np.zeros(n)
    adv_h, adv_f = h.copy(), -f.copy()
    distances, group_sizes = [], []
    if method in {"R1", "R2", "R3"}:
        adv_h, adv_f = np.zeros(n), np.zeros(n)
        groups = np.digitize(x, boundaries)
        for i in range(n):
            candidates = np.flatnonzero(np.arange(n) != i)
            if method == "R2":
                candidates = candidates[groups[candidates] == groups[i]]
            elif method == "R3":
                # Deterministic tie resolution, always excluding self.
                order = np.lexsort((candidates, np.abs(x[candidates] - x[i])))
                candidates = candidates[order[:neighbors]]
            group_sizes.append(len(candidates))
            if len(candidates):
                adv_h[i] = h[i] - h[candidates].mean()
                adv_f[i] = f[candidates].mean() - f[i]
                distances.extend(np.abs(x[candidates] - x[i]).tolist())
    if method == "RG":
        alpha = penalty = 0.
    advantages = adv_g + alpha * adv_h + penalty * adv_f
    diagnostics = {
        "eligible_episodes": float(n), "cutoff_episodes": float(len(episodes) - n),
        "advantage_std": float(advantages.std()), "advantage_mean": float(advantages.mean()),
        "objective_advantage_std": float(adv_g.std()),
        "auxiliary_residual_std": float(adv_h.std()), "failure_residual_std": float(adv_f.std()),
        "auxiliary_residual_mean": float(adv_h.mean()), "failure_residual_mean": float(adv_f.mean()),
        "neighbor_distance_mean": float(np.mean(distances)) if distances else 0.,
        "neighbor_distance_max": float(max(distances)) if distances else 0.,
        "comparison_count_mean": float(np.mean(group_sizes)) if group_sizes else 0.,
        "singleton_fraction": float(np.mean(np.asarray(group_sizes) == 0)) if group_sizes else 0.,
    }
    return eligible, advantages, diagnostics


def update_trajectories(policy, optimizer, episodes, method, alpha, penalty, horizon,
                        boundaries, neighbors=7, entropy_coef=0., diagnostics=None):
    eligible, advantages, details = trajectory_advantages(
        episodes, method, alpha, penalty, horizon, boundaries, neighbors)
    if diagnostics is not None:
        diagnostics.update(details)
    if not len(eligible):
        if diagnostics is not None:
            diagnostics.update(policy_kl=0., actor_grad_norm=0., clip_fraction=0.)
        return 0.
    device = next(policy.parameters()).device
    selected = [episodes[i] for i in eligible]
    observations = torch.as_tensor(np.concatenate([e.observations for e in selected]), device=device)
    latents = torch.as_tensor(np.concatenate([e.latents for e in selected]), device=device)
    lengths = [len(e.rewards) for e in selected]
    logs = policy.log_probability(observations, latents)
    trajectory_logs = torch.stack([part.sum() for part in logs.split(lengths)])
    signal = torch.as_tensor(advantages, dtype=logs.dtype, device=device)
    loss = -(trajectory_logs * signal.detach()).mean()
    if entropy_coef:
        # Shared exploration regularizer; logged independently of reward signals.
        loss = loss - entropy_coef * policy.entropy(observations).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite trajectory loss; refusing the update")
    optimizer.zero_grad()
    loss.backward()
    actor_parameters = [*policy.actor.parameters(), policy.log_std]
    grad_norm = np.sqrt(sum(float(p.grad.square().sum()) for p in actor_parameters if p.grad is not None))
    if not np.isfinite(grad_norm):
        raise FloatingPointError("Nonfinite trajectory gradient; refusing the update")
    # No gradient clipping: this is the stated trajectory estimator.
    optimizer.step()
    if diagnostics is not None:
        with torch.no_grad():
            log_ratio = policy.log_probability(observations, latents) - logs.detach()
            diagnostics["policy_kl"] = float((log_ratio.exp() - 1 - log_ratio).mean())
        diagnostics["actor_grad_norm"] = float(grad_norm)
        diagnostics["clip_fraction"] = 0.
    return float(loss.detach())
