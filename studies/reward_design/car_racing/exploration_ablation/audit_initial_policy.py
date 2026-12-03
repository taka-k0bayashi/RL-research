"""Post-hoc deterministic evaluation of the exact 3-control initialization.

Reads final checkpoints and saved configuration; does not train or alter runs.
One episode per seed suffices for this fixed course and deterministic reset.
"""
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rl_lab.algorithms.car_racing_ppo import Policy
from rl_lab.car_racing_research import Config, evaluate


def main():
    study = Path(__file__).resolve().parent
    repo = next(parent for parent in study.parents if (parent / "lab/pyproject.toml").is_file())
    configs = json.loads((study / "data/configs.json").read_text(encoding="utf-8"))
    config = replace(Config(**configs["A2"]), device="cpu", evaluate_episodes=1)
    calibration = json.loads((study / "data/calibration.json").read_text(encoding="utf-8"))
    provenance = json.loads((study / "data/provenance.json").read_text(encoding="utf-8"))
    sources = ("lab/src/rl_lab/algorithms/car_racing_ppo.py", "lab/src/rl_lab/car_racing_research.py",
               "lab/src/rl_lab/envs/car_racing_state.py")
    for name in sources:
        if hashlib.sha256((repo / name).read_bytes()).hexdigest() != provenance["source_sha256"][name]:
            raise ValueError(f"Initialization/evaluation source differs from training: {name}")
    torch.set_num_threads(1)
    records = []
    for seed in config.seeds:
        torch.manual_seed(seed)
        policy = Policy(config.action_dim)
        initial = evaluate(policy, config, calibration["boundaries"])
        checkpoint = repo / "runs/car-racing-remaining/phase2/jobs/A2/A2" / f"seed-{seed}/checkpoint.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        final = json.loads(checkpoint.with_name("summary.json").read_text(encoding="utf-8"))
        parameter_change = max(float((value-saved["policy"][name]).abs().max())
                               for name, value in policy.state_dict().items())
        records.append({"seed": seed, "initial_progress": initial["progress"],
                        "final_progress": final["progress"],
                        "progress_change": final["progress"]-initial["progress"],
                        "initial_stationary_rate": initial["stationary_rate"],
                        "final_stationary_rate": final["stationary_rate"],
                        "initial_failure_rate": initial["failure_rate"],
                        "final_failure_rate": final["failure_rate"],
                        "max_parameter_absolute_change": parameter_change})
    output = study / "data/initial_policy_audit.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {"kind": "post_hoc_audit", "audit_date": "2026-12-03",
                "training": False, "device": "cpu", "episodes_per_initial_policy": 1,
                "track_seed": config.track_seed, "horizon": config.horizon, "seeds": list(config.seeds),
                "source_sha256": {name: provenance["source_sha256"][name] for name in sources},
                "initial_progress_mean": float(np.mean([r["initial_progress"] for r in records])),
                "initial_progress_std": float(np.std([r["initial_progress"] for r in records], ddof=1)),
                "final_progress_mean": float(np.mean([r["final_progress"] for r in records])),
                "mean_progress_change": float(np.mean([r["progress_change"] for r in records])),
                "interpretation": "Threshold qualification is also passed by untrained policies. This does not demonstrate improved driving skill; parameters did change."}
    (study / "data/initial_policy_audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
