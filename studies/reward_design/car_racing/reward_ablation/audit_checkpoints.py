"""Diagnose archived policies without updating parameters or original run files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy, collect, summarize
from rl_lab.car_racing_research import Config, environment


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(policy, observation):
    with torch.no_grad():
        distribution = policy.distribution(torch.from_numpy(observation))
        generator = torch.Generator().manual_seed(20261202)
        latent = distribution.mean + distribution.stddev * torch.randn(8192, 3, generator=generator)
        actions = policy.action(latent)
        deterministic = policy.action(distribution.mean)
        jacobian = (2 * (np.log(2) - latent - torch.nn.functional.softplus(-2 * latent))).sum(-1)
        entropy = -distribution.log_prob(latent).sum(-1) + jacobian - 2 * np.log(2)
        row = {"transformed_entropy_estimate": float(entropy.mean()),
               "latent_entropy": float(distribution.entropy().sum()),
               "overlap_rate": float(((actions[:, 1] > .1) & (actions[:, 2] > .1)).float().mean())}
        for j, name in enumerate(("steer", "gas", "brake")):
            row[f"deterministic_{name}"] = float(deterministic[j])
            row[f"latent_mean_{name}"] = float(distribution.mean[j])
            row[f"latent_std_{name}"] = float(distribution.stddev[j])
            row[f"action_mean_{name}"] = float(actions[:, j].mean())
            row[f"action_std_{name}"] = float(actions[:, j].std(correction=0))
    return row


def audit(run, output, stochastic_episodes):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    config = Config(**json.loads((run / "config.json").read_text(encoding="utf-8")))
    calibration = json.loads((run / "calibration.json").read_text(encoding="utf-8"))
    boundaries = calibration["boundaries"]
    env = environment(config)
    snapshots, rollouts = [], []
    try:
        initial_observation = env.reset()
        for seed in config.seeds:
            torch.manual_seed(seed)
            initial = Policy()
            snapshots.append({"method": "initial", "seed": seed, **snapshot(initial, initial_observation)})
            for method in "ABCD":
                saved = torch.load(run / method / f"seed-{seed}" / "checkpoint.pt",
                                   map_location="cpu", weights_only=True)
                policy = Policy()
                policy.load_state_dict(saved["policy"])
                snapshots.append({"method": method, "seed": seed, **snapshot(policy, initial_observation)})
                for mode, count in (("deterministic", 1), ("stochastic", stochastic_episodes)):
                    torch.manual_seed(10000 + seed)
                    episodes = []
                    for _ in range(count):
                        batch, _ = collect(policy, [env], config.horizon, deterministic=mode == "deterministic")
                        episodes.extend(batch)
                    metrics = summarize(episodes, config.horizon, boundaries)
                    rollouts.append({"method": method, "seed": seed, "mode": mode,
                                     "episodes": count, **metrics})
                    if mode == "deterministic":
                        original = json.loads((run / method / f"seed-{seed}" / "summary.json").read_text())
                        if not np.isclose(metrics["progress"], original["progress"], atol=1e-8):
                            raise ValueError(f"Replay differs from original evaluation: {method}/{seed}")
                print(f"audited {method} seed={seed}", flush=True)
    finally:
        env.close()
    final = [row for row in rollouts if row["mode"] == "deterministic"]
    reward_scale = [{"method": method,
                     "objective": float(np.mean([row["objective"] for row in final if row["method"] == method])),
                     "weighted_auxiliary": float(2 * np.mean([row["auxiliary_reward"] for row in final if row["method"] == method])),
                     "weighted_exclusion": float(-5 * np.mean([row["failure_rate"] for row in final if row["method"] == method]))}
                    for method in "ABCD"]
    reward_scale.append({"method": "ideal_center_stop", "objective": 0., "weighted_auxiliary": 2., "weighted_exclusion": 0.})
    for row in reward_scale:
        row["composite_B_reward"] = row["objective"] + row["weighted_auxiliary"] + row["weighted_exclusion"]
    write_csv(output / "checkpoint_action_snapshots.csv", snapshots)
    write_csv(output / "checkpoint_rollouts.csv", rollouts)
    write_csv(output / "reward_scale.csv", reward_scale)
    (output / "audit_metadata.json").write_text(json.dumps({
        "source_run": str(run), "snapshot_state": "fixed course initial observation",
        "snapshot_samples": 8192, "snapshot_generator_seed": 20261202,
        "stochastic_rollout_seed": "10000 + training seed (reset for each policy)",
        "stochastic_episodes_per_policy": stochastic_episodes,
        "note": "Final checkpoint audit only. Historical KL, advantages, gradients and entropy trajectories cannot be reconstructed.",
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/car-racing-B-seed0"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--stochastic-episodes", type=int, default=4)
    args = parser.parse_args()
    if args.stochastic_episodes < 1:
        parser.error("--stochastic-episodes must be positive")
    audit(args.run_dir, args.output, args.stochastic_episodes)


if __name__ == "__main__":
    main()
