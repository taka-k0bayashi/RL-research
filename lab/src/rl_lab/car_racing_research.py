"""CLI for fixed-track reward-design experiments."""
import argparse
import csv
import json
import random
import shutil
import tomllib
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from rl_lab.algorithms.car_racing_ppo import (
    Policy, collect, prepare_batch, summarize, update,
)
from rl_lab.envs.car_racing_state import CarRacingStateEnvironment
from rl_lab.algorithms.car_racing_trajectory import update_trajectories


@dataclass(frozen=True)
class Config:
    methods: tuple = ("B", "A", "C", "D")
    seeds: tuple = (0, 1, 2, 3, 4)
    track_seed: int = 42
    horizon: int = 512
    sigma: float = 2.0
    stationary_threshold: float = 0.5
    alpha: float = 2.0
    penalty: float = 5.0
    total_steps: int = 1_000_000
    num_envs: int = 32
    learning_rate: float = 0.0003
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch_size: int = 256
    evaluate_episodes: int = 8
    evaluate_every: int = 10
    device: str = "cpu"
    diagnostics: bool = False
    action_dim: int = 3
    entropy_coef: float = 0.0
    learner: str = "ppo"
    neighbors: int = 7

    def validate(self):
        supported = set("ABCDEF") | {"A1", "A2", "A3", "RG", "R0", "R1", "R2", "R3"}
        if not self.methods or set(self.methods) - supported or not self.seeds:
            raise ValueError("Specify supported methods and at least one seed")
        if self.action_dim not in (2, 3) or self.entropy_coef < 0 or self.neighbors < 1:
            raise ValueError("Invalid action, entropy or neighbor configuration")
        if self.learner not in {"ppo", "trajectory"}:
            raise ValueError("Unknown learner")
        if any(m.startswith("R") != (self.learner == "trajectory") for m in self.methods):
            raise ValueError("Trajectory methods require the trajectory learner")
        if any(getattr(self, name) < 1 for name in (
            "horizon", "total_steps", "num_envs", "epochs", "minibatch_size",
            "evaluate_episodes", "evaluate_every",
        )):
            raise ValueError("Step, episode and batch counts must be positive")
        if (self.sigma <= 0 or self.stationary_threshold < 0 or self.learning_rate <= 0
                or self.alpha < 0 or self.penalty < 0 or not 0 <= self.gae_lambda <= 1
                or not 0 < self.clip < 1):
            raise ValueError("Invalid reward or optimizer parameters")


def environment(config, render_mode=None):
    return CarRacingStateEnvironment(config.track_seed, config.horizon, config.sigma,
                                     config.stationary_threshold, render_mode)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def calibrate(config, output, episodes):
    """Shared speed groups from reproducible throttle/steering probe policies."""
    if episodes < 6:
        raise ValueError("Use at least six calibration episodes")
    rng = np.random.default_rng(12345)
    env = environment(config)
    records = []
    try:
        for i in range(episodes):
            observation = env.reset()
            speeds = []
            for _ in range(config.horizon):
                # Include stopping and several speeds; these are probes, not trained agents.
                gas, brake = ((0., 0.), (.15, .5), (.35, .5),
                              (.5, .2), (.5, 0.), (1., 0.))[i % 6]
                steer = np.clip(-2 * observation[4] + rng.normal(0, 0.1), -1, 1)
                result = env.step([steer, gas, brake])
                observation = result.observation
                speeds.append(result.speed)
                if result.terminated or result.truncated:
                    break
            records.append({"mean_speed": float(np.mean(speeds)), "length": len(speeds),
                            "failure": result.reward.exclusion, "gas": gas, "brake": brake})
    finally:
        env.close()
    boundaries = np.quantile([r["mean_speed"] for r in records], [1/3, 2/3]).tolist()
    if boundaries[0] >= boundaries[1]:
        raise ValueError("Calibration produced degenerate speed groups")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"boundaries": boundaries, "units": "world_units/second",
                        "track_seed": config.track_seed, "horizon": config.horizon,
                        "probe_seed": 12345, "episodes": records})
    print(f"calibration={output} boundaries={boundaries}", flush=True)


def load_boundaries(path, config):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["track_seed"] != config.track_seed or data["horizon"] != config.horizon:
        raise ValueError("Calibration course/horizon differs from experiment")
    bounds = np.asarray(data["boundaries"], dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("Expected two ordered finite speed boundaries")
    return bounds.tolist(), data


def append_rows(path, rows):
    exists = path.exists()
    fields = list(rows[0])
    if exists:
        with path.open(encoding="utf-8", newline="") as file:
            fields = next(csv.reader(file))
        if any(set(row) - set(fields) for row in rows):
            raise ValueError(f"CSV schema changed: {path}")
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def log_metrics(writer, prefix, metrics, steps):
    for key, value in metrics.items():
        if value is not None:
            writer.add_scalar(f"{prefix}/{key}", value, steps)


def evaluate(policy, config, boundaries, render=False):
    env = environment(config, "human" if render else None)
    episodes = []
    try:
        for _ in range(config.evaluate_episodes):
            batch, _ = collect(policy, [env], config.horizon, deterministic=True)
            episodes.extend(batch)
    finally:
        env.close()
    return summarize(episodes, config.horizon, boundaries)


def train_one(config, method, seed, directory, boundaries, resume=None):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    policy = Policy(config.action_dim).to(config.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
    steps, iteration = 0, 0
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["method"] != method or saved["seed"] != seed:
            raise ValueError("Checkpoint method/seed mismatch")
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if config.device.startswith("cuda") and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        steps, iteration = saved["steps"], saved["iteration"]
        # Logs may have been flushed after an update but before its checkpoint.
        # Remove such uncommitted rows before replaying that update.
        for name in ("episodes.csv", "evaluation.csv", "diagnostics.csv"):
            path = directory / name
            if path.exists():
                with path.open(encoding="utf-8", newline="") as file:
                    reader = csv.DictReader(file)
                    fields = reader.fieldnames
                    rows = [row for row in reader if int(row["steps"]) <= steps]
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
    directory.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(directory / "tensorboard"), purge_step=steps if resume else None)
    envs = [environment(config) for _ in range(config.num_envs)]

    def save():
        temporary = directory / "checkpoint.tmp"
        torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "steps": steps, "iteration": iteration, "seed": seed, "method": method,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if config.device.startswith("cuda") else [],
                    "config": asdict(config), "boundaries": boundaries}, temporary)
        temporary.replace(directory / "checkpoint.pt")

    if not resume:
        save()
    try:
        while steps < config.total_steps:
            diagnostics = {} if config.diagnostics else None
            episodes, used = collect(policy, envs, config.total_steps - steps, diagnostics=diagnostics)
            if config.learner == "trajectory":
                groups = np.digitize([e.metrics(config.horizon)["mean_speed"] for e in episodes], boundaries)
                loss = update_trajectories(policy, optimizer, episodes, method, config.alpha,
                                          config.penalty, config.horizon, boundaries,
                                          config.neighbors, config.entropy_coef, diagnostics)
            else:
                batch, groups = prepare_batch(episodes, method, config.alpha, config.penalty,
                                              config.horizon, boundaries, config.gae_lambda)
                loss = update(policy, optimizer, batch, config.epochs,
                              config.minibatch_size, config.clip, diagnostics=diagnostics,
                              entropy_coef=config.entropy_coef)
            steps += used
            iteration += 1
            metrics = summarize(episodes, config.horizon, boundaries)
            rows = [{"steps": steps, "iteration": iteration,
                     **e.metrics(config.horizon), "speed_group": int(group)}
                    for e, group in zip(episodes, groups)]
            append_rows(directory / "episodes.csv", rows)
            log_metrics(writer, "train", metrics, steps)
            writer.add_scalar("optimizer/loss", loss, steps)
            if diagnostics is not None:
                append_rows(directory / "diagnostics.csv", [{"steps": steps, **diagnostics}])
                log_metrics(writer, "diagnostics", diagnostics, steps)
            print(f"method={method} seed={seed} steps={steps}/{config.total_steps} "
                  f"progress={metrics['progress']:.2f} failure={metrics['failure_rate']:.3f} "
                  f"stationary={metrics['stationary_rate']:.3f}", flush=True)
            if iteration % config.evaluate_every == 0 or steps == config.total_steps:
                evaluation = evaluate(policy, config, boundaries)
                append_rows(directory / "evaluation.csv", [{"steps": steps, **evaluation}])
                log_metrics(writer, "evaluation", evaluation, steps)
                write_json(directory / "summary.json", {
                    "method": method, "seed": seed, "steps": steps, **evaluation,
                })
            save()
            writer.flush()
    except KeyboardInterrupt:
        # Discard an unfinished collection/update and resume the last completed update.
        print(f"interrupted: resume from {directory / 'checkpoint.pt'}", flush=True)
        raise
    finally:
        writer.close()
        for env in envs:
            env.close()


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for method in sorted(p.name for p in root.iterdir() if p.is_dir()):
        paths = list(root.glob(f"{method}/seed-*/evaluation.csv"))
        if not paths:
            continue
        records = []
        for path in paths:
            with path.open(encoding="utf-8") as file:
                records.append(list(csv.DictReader(file)))
        # Interpolate each seed only within the common observed experience range.
        lower = max(float(rows[0]["steps"]) for rows in records)
        upper = min(float(rows[-1]["steps"]) for rows in records)
        if lower > upper:
            continue
        grid = np.linspace(lower, upper, 100)
        for axis, metric in zip(axes, ("progress", "failure_rate", "stationary_rate")):
            values = np.stack([np.interp(grid, [float(r["steps"]) for r in rows],
                                        [float(r[metric]) for r in rows]) for rows in records])
            mean, std = values.mean(0), values.std(0)
            line = axis.plot(grid, mean, label=f"{method} (n={len(records)})")[0]
            axis.fill_between(grid, mean-std, mean+std, color=line.get_color(), alpha=.15)
            axis.set(xlabel="Environment steps", ylabel=metric)
            axis.grid(alpha=.2)
            axis.legend()
    figure.tight_layout()
    figure.savefig(root / "comparison.png", dpi=160)
    plt.close(figure)
    print(root / "comparison.png")


def aggregate(root, config):
    """Refresh a reviewable report after each completed seed, including paired deltas."""
    metrics = ("progress", "mean_speed", "failure_rate", "stationary_rate",
               "center_deviation", "auxiliary_reward", "objective")
    summaries = {}
    rows = []
    pending = []
    for method in config.methods:
        summaries[method] = {}
        for seed in config.seeds:
            path = root / method / f"seed-{seed}" / "summary.json"
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if data is None or data["steps"] != config.total_steps:
                pending.append({"method": method, "seed": seed})
                continue
            summaries[method][seed] = data
        completed = list(summaries[method].values())
        if completed:
            row = {"method": method, "completed_seeds": len(completed)}
            for metric in metrics:
                values = [data[metric] for data in completed]
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
            rows.append(row)
    if rows:
        with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    paired = {}
    for method, reference in (("A", "B"), ("C", "B"), ("D", "B"), ("E", "B"), ("F", "A")):
        common = sorted(set(summaries.get(reference, {})) & set(summaries.get(method, {})))
        if common:
            paired[f"{method}_minus_{reference}"] = {
                "seeds": common,
                **{metric: float(np.mean([summaries[method][seed][metric]
                                          - summaries[reference][seed][metric] for seed in common]))
                   for metric in metrics},
            }
    equivalence = {}
    for seed in sorted(set(summaries.get("E", {})) & set(summaries.get("B", {}))):
        e_path, b_path = (root / method / f"seed-{seed}" for method in ("E", "B"))
        e_policy = torch.load(e_path / "checkpoint.pt", weights_only=True, map_location="cpu")["policy"]
        b_policy = torch.load(b_path / "checkpoint.pt", weights_only=True, map_location="cpu")["policy"]
        equivalence[str(seed)] = {
            "episode_logs_identical": (e_path / "episodes.csv").read_bytes() == (b_path / "episodes.csv").read_bytes(),
            "policy_tensors_identical": all(torch.equal(value, b_policy[name]) for name, value in e_policy.items()),
        }
    write_json(root / "comparison.json", {
        "complete": not pending, "pending": pending, "methods": rows,
        "paired_mean_differences": paired,
        "E_B_equivalence": equivalence,
        "interpretation": "Descriptive seed comparisons only; causal hypotheses are not automatically accepted.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "train", "evaluate", "plot"))
    parser.add_argument("--config", type=Path, default=Path("experiments/car_racing_research.toml"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/car-racing-calibration.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--methods", nargs="+", choices=list("ABCDEF") + ["A1", "A2", "A3", "RG", "R0", "R1", "R2", "R3"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--probe-episodes", type=int, default=48)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference-run", type=Path,
                        help="Reuse compatible completed A/B checkpoints in a new experiment")
    parser.add_argument("--continue-suite", action="store_true",
                        help="Resume unfinished seeds and skip completed seeds in an existing run")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "plot":
        if args.output is None:
            parser.error("plot requires --output RUN_DIRECTORY")
        plot(args.output)
        return
    with args.config.open("rb") as file:
        config = Config(**tomllib.load(file))
    overrides = {key: getattr(args, key) for key in ("methods", "seeds", "total_steps", "num_envs")
                 if getattr(args, key) is not None}
    config = replace(config, **overrides)
    config.validate()
    if args.checkpoint and args.continue_suite:
        parser.error("Choose --checkpoint or --continue-suite")
    if args.reference_run and (args.checkpoint or args.continue_suite):
        parser.error("--reference-run is for a new suite; resume it with --continue-suite")
    if args.command == "calibrate":
        calibrate(config, args.calibration, args.probe_episodes)
        return
    if args.command == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        config = Config(**saved["config"])
        boundaries = saved["boundaries"]
        policy = Policy(config.action_dim).to(config.device)
        policy.load_state_dict(saved["policy"])
        print(json.dumps(evaluate(policy, config, boundaries, args.render), indent=2))
        return
    boundaries, calibration = load_boundaries(args.calibration, config)
    root = args.output or Path("runs") / datetime.now().strftime("car-racing-research-%Y%m%d-%H%M%S")
    if args.checkpoint:
        saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        previous = Config(**saved["config"])
        # Changing reward, course or grouping on resume invalidates the experiment.
        permitted = {"total_steps", "methods", "seeds", "device"}
        if any(getattr(config, k) != getattr(previous, k) for k in asdict(config) if k not in permitted):
            raise ValueError("Resume configuration differs from checkpoint")
        if saved["boundaries"] != boundaries:
            raise ValueError("Resume speed boundaries differ from checkpoint")
        config = replace(config, methods=[saved["method"]], seeds=[saved["seed"]])
    elif root.exists() and args.continue_suite:
        previous = Config(**json.loads((root / "config.json").read_text(encoding="utf-8")))
        if any(getattr(config, key) != getattr(previous, key)
               for key in asdict(config) if key not in {"methods", "seeds", "device"}):
            raise ValueError("Suite configuration differs from existing experiment")
        existing = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
        if existing["boundaries"] != boundaries:
            raise ValueError("Suite speed boundaries differ from existing experiment")
    elif root.exists():
        parser.error("Output directory already exists; use a new directory or --checkpoint")
    root.mkdir(parents=True, exist_ok=True)
    if args.reference_run:
        references = []
        for method in ("A", "B"):
            if method not in config.methods:
                continue
            for seed in config.seeds:
                source = args.reference_run / method / f"seed-{seed}"
                saved = torch.load(source / "checkpoint.pt", weights_only=True, map_location="cpu")
                previous = Config(**saved["config"])
                if (saved["method"] != method or saved["seed"] != seed
                        or saved["steps"] != config.total_steps or saved["boundaries"] != boundaries
                        or any(getattr(config, key) != getattr(previous, key) for key in asdict(config)
                               if key not in {"methods", "seeds", "diagnostics"})):
                    raise ValueError(f"Incompatible reference experiment: {source}")
                summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
                if summary["steps"] != config.total_steps:
                    raise ValueError(f"Incomplete reference summary: {source}")
                references.append((source, root / method / f"seed-{seed}"))
        for source, destination in references:
            shutil.copytree(source, destination)
        write_json(root / "references.json", {"source": str(args.reference_run),
                   "methods": [m for m in ("A", "B") if m in config.methods],
                   "note": "Original runs copied without retraining; added diagnostics were not available historically."})
    if not args.checkpoint or not (root / "config.json").exists():
        write_json(root / "config.json", asdict(config))
        write_json(root / "calibration.json", calibration)
    print(f"run={root.resolve()}", flush=True)
    try:
        aggregate(root, config)
        for seed in config.seeds:
            for method in config.methods:
                directory = root / method / f"seed-{seed}"
                checkpoint = args.checkpoint
                if (args.continue_suite or args.reference_run) and (directory / "checkpoint.pt").exists():
                    checkpoint = directory / "checkpoint.pt"
                    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
                    previous = Config(**saved["config"])
                    if (saved["method"] != method or saved["seed"] != seed
                            or saved["boundaries"] != boundaries
                            or any(getattr(config, k) != getattr(previous, k)
                                   for k in asdict(config) if k not in {"methods", "seeds", "device", "diagnostics"})):
                        raise ValueError(f"Incompatible suite checkpoint: {checkpoint}")
                    if saved["steps"] == config.total_steps and (directory / "summary.json").exists():
                        print(f"skip completed method={method} seed={seed}", flush=True)
                        continue
                elif args.continue_suite and directory.exists():
                    raise ValueError(f"Existing seed has no checkpoint: {directory}")
                train_one(config, method, seed, directory, boundaries, checkpoint)
                aggregate(root, config)
                plot(root)
    except KeyboardInterrupt:
        return
    plot(root)


if __name__ == "__main__":
    main()
