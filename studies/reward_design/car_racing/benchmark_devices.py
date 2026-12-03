"""Compare the current CarRacing trajectory workload on CPU and CUDA.

Reads a completed checkpoint only. Never resumes or changes a research run.
The full collection timings share policy weights but device RNG streams differ.
Update timings reuse exactly the same CPU-collected trajectories on both devices.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy, collect
from rl_lab.algorithms.car_racing_trajectory import update_trajectories
from rl_lab.car_racing_research import Config, environment


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/car-racing-device-benchmark.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = Config(**saved["config"])
    base = Policy(config.action_dim)
    base.load_state_dict(saved["policy"])
    observations = torch.as_tensor(np.random.default_rng(171).normal(size=(32, 16)).astype(np.float32))
    cpu_actions = base.action(base.distribution(observations).mean).detach()
    cuda = copy.deepcopy(base).to("cuda")
    gpu_actions = cuda.action(cuda.distribution(observations.to("cuda")).mean).detach().cpu()
    report = {"checkpoint": str(args.checkpoint), "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
              "concurrent_training": True,
              "max_action_absolute_difference": float((cpu_actions-gpu_actions).abs().max()),
              "configuration": {"environments": config.num_envs, "horizon": config.horizon,
                                "action_dim": config.action_dim, "entropy_coef": config.entropy_coef},
              "timings": {}, "limitations": [
                  "Production CPU jobs kept running; this is an in-situ comparison, not an isolated hardware benchmark.",
                  "Device RNG streams differ; full collections may follow different trajectories.",
                  "Update timings use identical fixed trajectories; CPU/CUDA learning paths are not bit-identical."]}
    # Tiny batched network with host observations and host controls, as used at every step.
    for device in ("cpu", "cuda"):
        policy = copy.deepcopy(base).to(device)
        for _ in range(10):
            with torch.no_grad():
                policy.action(policy.distribution(observations.to(device)).mean).cpu().numpy()
        sync(device)
        start = time.perf_counter()
        for _ in range(256):
            with torch.no_grad():
                policy.action(policy.distribution(observations.to(device)).mean).cpu().numpy()
        sync(device)
        report["timings"][device] = {"inference_with_transfer_ms": 1000*(time.perf_counter()-start)/256}
    # Real 32-environment collection, not a synthetic matrix multiply benchmark.
    fixed_episodes = None
    for device in ("cpu", "cuda"):
        torch.manual_seed(171)
        policy = copy.deepcopy(base).to(device)
        envs = [environment(config) for _ in range(config.num_envs)]
        try:
            sync(device)
            start = time.perf_counter()
            episodes, steps = collect(policy, envs, config.num_envs*config.horizon, diagnostics={})
            sync(device)
            elapsed = time.perf_counter()-start
            report["timings"][device].update(collection_seconds=elapsed,
                                              collection_steps=steps, steps_per_second=steps/elapsed)
            if device == "cpu":
                fixed_episodes = episodes
        finally:
            for env in envs:
                env.close()
        print(f"{device} collection={elapsed:.3f}s steps={steps}", flush=True)
    for device in ("cpu", "cuda"):
        torch.manual_seed(172)
        policy = copy.deepcopy(base).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)
        arguments = (fixed_episodes, saved["method"], config.alpha, config.penalty,
                     config.horizon, saved["boundaries"], config.neighbors, config.entropy_coef)
        update_trajectories(policy, optimizer, *arguments, diagnostics={})
        sync(device)
        start = time.perf_counter()
        for _ in range(8):
            update_trajectories(policy, optimizer, *arguments, diagnostics={})
        sync(device)
        report["timings"][device]["trajectory_update_seconds"] = (time.perf_counter()-start)/8
        report["timings"][device]["cohort_seconds_estimate"] = (
            report["timings"][device]["collection_seconds"]
            + report["timings"][device]["trajectory_update_seconds"])
    report["cuda_speedup_estimate"] = (report["timings"]["cpu"]["cohort_seconds_estimate"]
                                          / report["timings"]["cuda"]["cohort_seconds_estimate"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
