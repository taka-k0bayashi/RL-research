"""Archive completed runs and regenerate study tables/figures without retraining."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = ("progress", "mean_speed", "failure_rate", "stationary_rate",
           "center_deviation", "auxiliary_reward", "objective")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(run, output):
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    final, curves, training = [], [], []
    archive = data / "training_episodes.csv.gz"
    with gzip.open(archive, "wt", encoding="utf-8", newline="") as stream:
        writer = None
        for method in sorted(config["methods"]):
            for seed in config["seeds"]:
                directory = run / method / f"seed-{seed}"
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                if summary["steps"] != config["total_steps"]:
                    raise ValueError(f"Incomplete experiment: {directory}")
                final.append(summary)
                curves.extend({"method": method, "seed": seed, **row}
                              for row in read_csv(directory / "evaluation.csv"))
                episodes = read_csv(directory / "episodes.csv")
                count = sum(int(row["length"]) for row in episodes)
                if count != config["total_steps"]:
                    raise ValueError(f"Experience budget mismatch: {directory}: {count}")
                for row in episodes:
                    record = {"method": method, "seed": seed, **row}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                train = {
                    "method": method, "seed": seed, "steps": count,
                    "episodes": len(episodes),
                    "failures": sum(float(row["failure_rate"]) for row in episodes),
                    "budget_cutoff_episodes": sum(row["budget_cutoff"] == "True" for row in episodes),
                }
                for group, name in enumerate(("low", "medium", "high")):
                    members = [row for row in episodes if int(row["speed_group"]) == group
                               and row["budget_cutoff"] != "True"]
                    train[f"{name}_episodes"] = len(members)
                    train[f"{name}_failures"] = sum(float(row["failure_rate"]) for row in members)
                training.append(train)
    write_csv(data / "final_evaluations.csv", final)
    write_csv(data / "evaluation_curves.csv", curves)
    write_csv(data / "training_summary.csv", training)
    for name in ("config.json", "calibration.json"):
        (data / name).write_bytes((run / name).read_bytes())
    manifest = {
        "source_run": run.name, "completed_runs": len(final),
        "total_training_steps": sum(row["steps"] for row in training),
        "B_C_identical_episode_logs_by_seed": {
            str(seed): (run / "B" / f"seed-{seed}" / "episodes.csv").read_bytes()
            == (run / "C" / f"seed-{seed}" / "episodes.csv").read_bytes()
            for seed in config["seeds"]
        },
        "note": "CSV evidence exported from the completed run; checkpoints and TensorBoard events remain in runs/.",
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(data.iterdir()) if path.is_file() and path.name != "manifest.json"},
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build(output):
    data = output / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archived evidence checksum mismatch: {name}")
    final = read_csv(data / "final_evaluations.csv")
    curves = read_csv(data / "evaluation_curves.csv")
    rows = []
    for method in "ABCD":
        members = [row for row in final if row["method"] == method]
        row = {"method": method, "seeds": len(members)}
        for metric in METRICS:
            values = np.asarray([float(r[metric]) for r in members])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
        rows.append(row)
    write_csv(output / "comparison.csv", rows)
    paired = []
    for row in final:
        if row["method"] == "B":
            continue
        baseline = next(r for r in final if r["method"] == "B" and r["seed"] == row["seed"])
        paired.append({"method": row["method"], "seed": row["seed"],
                       **{metric: float(row[metric]) - float(baseline[metric]) for metric in METRICS}})
    write_csv(output / "paired_differences.csv", paired)

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    labels = {"A": "A: objective", "B": "B: PPO", "C": "C: exclusion correction",
              "D": "D: both corrections"}
    for method in "ABCD":
        seeds = sorted({row["seed"] for row in curves if row["method"] == method})
        series = [[row for row in curves if row["method"] == method and row["seed"] == seed]
                  for seed in seeds]
        grid = np.linspace(max(float(r[0]["steps"]) for r in series),
                           min(float(r[-1]["steps"]) for r in series), 150)
        for axis, metric in zip(axes, ("progress", "failure_rate", "stationary_rate")):
            values = np.stack([np.interp(grid, [float(p["steps"]) for p in r],
                                        [float(p[metric]) for p in r]) for r in series])
            mean, std = values.mean(0), values.std(0, ddof=1)
            line = axis.plot(grid, mean, label=labels[method])[0]
            axis.fill_between(grid, mean-std, mean+std, color=line.get_color(), alpha=.12)
            axis.set(xlabel="Environment steps", ylabel=metric)
            axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("Fixed-track CarRacing: deterministic evaluation, 5 training seeds (mean +/- sample SD)")
    figure.tight_layout()
    figure.savefig(figures / "learning_curves.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, method in enumerate("ABCD"):
        members = [row for row in final if row["method"] == method]
        for axis, metric in zip(axes, ("progress", "stationary_rate")):
            values = [float(row[metric]) for row in members]
            axis.scatter(i + np.linspace(-.1, .1, len(values)), values, label=method)
            axis.plot([i-.2, i+.2], [np.mean(values)] * 2, color="black")
            axis.set(xticks=range(4), xticklabels=list("ABCD"), ylabel=metric)
            axis.grid(axis="y", alpha=.2)
    figure.suptitle("Final evaluation: each dot is one training seed; bar is mean")
    figure.tight_layout()
    figure.savefig(figures / "final_seeds.png", dpi=160)
    plt.close(figure)
    for row in rows:
        print(f"{row['method']}: progress={row['progress_mean']:.6f}, stationary={row['stationary_rate_mean']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Export original run before rebuilding figures")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.run_dir:
        export(args.run_dir, args.output)
    build(args.output)


if __name__ == "__main__":
    main()
