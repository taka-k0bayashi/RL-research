"""Compare exploration settings, select shared controls, and compare relative evaluation.

Only subprocess completion events advance the pipeline. No model polls training
logs. Re-running the same command resumes compatible unfinished jobs.
"""
import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from rl_lab.car_racing_research import Config, load_boundaries


STUDIES = Path(__file__).resolve().parent
REPO = next(parent for parent in STUDIES.parents if (parent / "lab/pyproject.toml").is_file())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_config(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(f"{key} = {json.dumps(value if not isinstance(value, tuple) else list(value))}"
                     for key, value in asdict(config).items()) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        previous = tomllib.loads(path.read_text(encoding="utf-8"))
        current = asdict(config)
        if any(previous.get(key) != (list(value) if isinstance(value, tuple) else value)
               for key, value in current.items() if key != "device"):
            raise ValueError(f"Refusing to change an existing experiment: {path}")
    path.write_text(text, encoding="utf-8")


def verified_records(root, configs):
    records = []
    for method, config in configs.items():
        for seed in config.seeds:
            directory = root / "jobs" / method / method / f"seed-{seed}"
            saved = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
            summary = read_json(directory / "summary.json")
            episodes = read_csv(directory / "episodes.csv")
            if (saved["steps"] != config.total_steps or summary["steps"] != config.total_steps
                    or sum(int(row["length"]) for row in episodes) != config.total_steps
                    or saved["method"] != method or saved["seed"] != seed):
                raise ValueError(f"Incomplete or incompatible evidence: {directory}")
            previous = Config(**saved["config"])
            if any(getattr(config, key) != getattr(previous, key) for key in asdict(config)
                   if key not in {"methods", "seeds", "diagnostics", "device"}):
                raise ValueError(f"Configuration mismatch: {directory}")
            records.append({"method": method, "seed": seed,
                            "summary": {**summary, "checkpoint_device": previous.device},
                            "directory": directory, "episodes": episodes})
    return records


def run_job(root, method, config, calibration):
    config.validate()
    config_path = root / "configs" / f"{method}.toml"
    write_config(config_path, config)
    output = root / "jobs" / method
    command = [sys.executable, "-u", "-m", "rl_lab.car_racing_research", "train",
               "--config", str(config_path), "--output", str(output), "--calibration", str(calibration)]
    if output.exists():
        command.append("--continue-suite")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"start {root.name}/{method}", flush=True)
    with (logs / f"{method}.stdout.log").open("a", encoding="utf-8") as stdout, \
            (logs / f"{method}.stderr.log").open("a", encoding="utf-8") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, cwd=REPO, check=True)
    verified_records(root, {method: config})
    print(f"complete {root.name}/{method}", flush=True)


def run_jobs(root, configs, calibration, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = {executor.submit(run_job, root, method, config, calibration): method
                   for method, config in configs.items()}
        for future in as_completed(pending):
            future.result()


def execution_config(root, method, config, device):
    """Keep completed jobs on their actual device; migrate only unfinished jobs."""
    output = root / "jobs" / method
    previous_path = output / "config.json"
    summaries = [output / method / f"seed-{seed}" / "summary.json" for seed in config.seeds]
    if previous_path.exists() and all(path.exists() and read_json(path)["steps"] == config.total_steps
                                      for path in summaries):
        return replace(config, device=read_json(previous_path).get("device", "cpu"))
    return replace(config, device=device)


def archive(root, study, configs, calibration, title):
    records = verified_records(root, configs)
    data = study / "data"
    data.mkdir(parents=True, exist_ok=True)
    final, training, curves, diagnostics = [], [], [], []
    with gzip.open(data / "training_episodes.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = None
        for record in records:
            method, seed, directory = record["method"], record["seed"], record["directory"]
            final.append(record["summary"])
            rows = record["episodes"]
            training.append({"method": method, "seed": seed,
                             "steps": sum(int(r["length"]) for r in rows), "episodes": len(rows),
                             "failures": sum(float(r["failure_rate"]) for r in rows),
                             "budget_cutoff_episodes": sum(r["budget_cutoff"] == "True" for r in rows)})
            for row in rows:
                row = {"method": method, "seed": seed, **row}
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            curves.extend({"method": method, "seed": seed, **r} for r in read_csv(directory / "evaluation.csv"))
            if (directory / "diagnostics.csv").exists():
                diagnostics.extend({"method": method, "seed": seed, **r}
                                   for r in read_csv(directory / "diagnostics.csv"))
    write_csv(data / "final_evaluations.csv", final)
    write_csv(data / "training_summary.csv", training)
    write_csv(data / "evaluation_curves.csv", curves)
    if diagnostics:
        write_csv(data / "training_diagnostics.csv", diagnostics)
    write_json(data / "configs.json", {m: asdict(c) for m, c in configs.items()})
    write_json(data / "calibration.json", read_json(calibration))
    execution_path = root
    while execution_path != execution_path.parent:
        if (execution_path / "device-transition.json").exists():
            write_json(data / "device-transition.json", read_json(execution_path / "device-transition.json"))
            break
        execution_path = execution_path.parent
    table = []
    for method in configs:
        rows = [r for r in final if r["method"] == method]
        result = {"method": method, "seeds": len(rows)}
        for metric in ("progress", "mean_speed", "failure_rate", "stationary_rate", "center_deviation", "auxiliary_reward"):
            values = [r[metric] for r in rows]
            result[metric] = float(np.mean(values))
            result[metric + "_std"] = float(np.std(values, ddof=1)) if len(rows) > 1 else 0.
        result["training_failures"] = int(sum(r["failures"] for r in training if r["method"] == method))
        table.append(result)
    write_csv(data / "comparison.csv", table)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = study / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric in zip(axes, ("progress", "failure_rate", "stationary_rate")):
        for method in configs:
            series = [[r for r in curves if r["method"] == method and r["seed"] == seed]
                      for seed in configs[method].seeds]
            low = max(float(s[0]["steps"]) for s in series)
            high = min(float(s[-1]["steps"]) for s in series)
            if low > high:
                continue
            grid = np.linspace(low, high, 100)
            values = np.asarray([np.interp(grid, [float(r["steps"]) for r in s],
                                          [float(r[metric]) for r in s]) for s in series])
            line = axis.plot(grid, values.mean(0), label=method)[0]
            axis.fill_between(grid, values.mean(0)-values.std(0), values.mean(0)+values.std(0),
                              alpha=.12, color=line.get_color())
        axis.set(xlabel="Environment steps", ylabel=metric)
        axis.grid(alpha=.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "learning_curves.png", dpi=160)
    plt.close(fig)
    lines = [f"# {title}", "", "全設定・全seedの規定ステップ数とチェックポイントの完了を確認しました。",
             "5学習seedの平均±標本標準偏差です。固定コースでの決定論的な8回評価は独立な8seedとは数えません。", "",
             "| 手法 | 前進距離 | 停止率 | 最終コースアウト率 | 学習中のコースアウト |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in table:
        lines.append(f"| {row['method']} | {row['progress']:.3f} ± {row['progress_std']:.3f} "
                     f"| {100*row['stationary_rate']:.2f}% ± {100*row['stationary_rate_std']:.2f}pt "
                     f"| {100*row['failure_rate']:.2f}% | {row['training_failures']} |")
    lines.extend(["", "![学習曲線](figures/learning_curves.png)", "",
                  "[seed別評価](data/final_evaluations.csv) / [学習要約](data/training_summary.csv) / "
                  "[設定](data/configs.json) / [校正](data/calibration.json)", ""])
    (study / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return records, table


def seal(study):
    paths = [p for p in study.rglob("*") if p.is_file() and p.name != "manifest.json"
             and "__pycache__" not in p.parts]
    write_json(study / "manifest.json", {
        "complete": True, "finished_at": datetime.now(timezone.utc).isoformat(),
        "sha256": {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})


def select_settings(records, configs):
    ranking = []
    for method in configs:
        rows = [r["summary"] for r in records if r["method"] == method]
        passed = [r["progress"] >= 20 and r["stationary_rate"] <= .2 for r in rows]
        ranking.append({"method": method, "passing_seeds": sum(passed), "all_seeds_pass": all(passed),
                        "minimum_progress": min(r["progress"] for r in rows),
                        "mean_progress": float(np.mean([r["progress"] for r in rows])),
                        "mean_stationary_rate": float(np.mean([r["stationary_rate"] for r in rows]))})
    ranking.sort(key=lambda r: (-r["passing_seeds"], -r["minimum_progress"], -r["mean_progress"],
                                r["mean_stationary_rate"], r["method"]))
    selected = ranking[0]
    return {"selected": selected["method"], "qualification_passed": selected["all_seeds_pass"],
            "rule": "rank passing_seeds, minimum_progress, mean_progress descending; stationary_rate and method ascending",
            "per_seed_criterion": "progress >= 20 world units AND stationary_rate <= 0.2",
            "ranking": ranking,
            "interpretation": "If not all five seeds pass, 軌跡単位の相対評価比較 remains exploratory; no learning-ability claim."}


def phase3_calibration(records, selection, original):
    values = [float(row["mean_speed"]) for record in records if record["method"] == selection["selected"]
              for row in record["episodes"] if row["budget_cutoff"] == "False"]
    bounds = np.quantile(values, [1/3, 2/3])
    fallback = "none"
    if bounds[0] >= bounds[1]:
        bounds = np.quantile(np.unique(values), [1/3, 2/3])
        fallback = "quantiles_of_unique_observed_speeds"
    if bounds[0] >= bounds[1]:
        bounds = np.asarray(original["boundaries"])
        fallback = "original_probe_boundaries_due_to_degenerate_speeds"
    return {"track_seed": original["track_seed"], "horizon": original["horizon"],
            "boundaries": bounds.tolist(), "units": "world_units/second",
            "source": "操作方式・探索設定の比較 selected method, all five seeds, completed training episodes",
            "selected_method": selection["selected"], "samples": len(values), "fallback": fallback,
            "note": "Frozen before 軌跡単位の相対評価比較; identical for every reward profile, method and seed."}


def append_report(path, lines):
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/car-racing-remaining"))
    parser.add_argument("--reference-run", type=Path, default=Path("runs/car-racing-phase1"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--migrate-device", action="store_true",
                        help="Record an explicit device/source-controller transition before resuming")
    parser.add_argument("--migrate-controller", action="store_true",
                        help="Record a controller-only relocation/change; learning sources must remain identical")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing a silent CPU fallback")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan = {"total_steps": args.total_steps, "seeds": args.seeds, "workers": args.workers,
            "reference_run": str(args.reference_run.resolve()), "protocol_version": 1}
    if (root / "plan.json").exists() and read_json(root / "plan.json") != plan:
        raise ValueError("Existing run has a different protocol")
    write_json(root / "plan.json", plan)
    source_paths = ["lab/src/rl_lab/algorithms/car_racing_ppo.py",
                    "lab/src/rl_lab/algorithms/car_racing_trajectory.py",
                    "lab/src/rl_lab/car_racing_research.py",
                    "lab/src/rl_lab/envs/car_racing_state.py",
                    "studies/reward_design/car_racing/run_remaining.py"]
    provenance = {"python": sys.version,
                  "packages": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "gymnasium", "Box2D")},
                  "source_sha256": {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in source_paths}}
    if args.total_steps == 1_000_000:
        reference = read_json(args.reference_run / "comparison.json")
        if not reference["complete"] or reference["pending"]:
            raise ValueError("報酬項の切り分け reference experiment is incomplete")
        provenance["reference_A_sha256"] = {
            f"seed-{seed}/{name}": hashlib.sha256((args.reference_run / "A" / f"seed-{seed}" / name).read_bytes()).hexdigest()
            for seed in args.seeds for name in ("checkpoint.pt", "summary.json", "episodes.csv")}
    if (root / "provenance.json").exists() and read_json(root / "provenance.json") != provenance:
        previous_provenance = read_json(root / "provenance.json")
        controllers = {"studies/reward_design/run_car_racing_remaining.py",
                       "studies/reward_design/car_racing/run_remaining.py"}
        old_hashes = {k: v for k, v in previous_provenance["source_sha256"].items() if k not in controllers}
        new_hashes = {k: v for k, v in provenance["source_sha256"].items() if k not in controllers}
        if (not (args.migrate_device or args.migrate_controller) or old_hashes != new_hashes
                or any(previous_provenance.get(k) != provenance.get(k)
                       for k in provenance if k != "source_sha256")):
            raise ValueError("Code or dependency versions changed; use a separate run directory")
        history_name = "provenance-before-controller-migration.json" if args.migrate_controller else "provenance-before-device-migration.json"
        write_json(root / "execution-history" / history_name, previous_provenance)
    write_json(root / "provenance.json", provenance)
    state = {"complete": False, "stage": "phase2", "started_at": datetime.now(timezone.utc).isoformat()}
    write_json(root / "status.json", state)
    study2, study3 = STUDIES / "exploration_ablation", STUDIES / "trajectory_comparison"
    study2.mkdir(exist_ok=True)
    study3.mkdir(exist_ok=True)
    # Small integration smoke runs must never overwrite the real research archive.
    if args.total_steps != 1_000_000 or args.seeds != [0, 1, 2, 3, 4]:
        study2, study3 = root / "smoke-studies" / "phase2", root / "smoke-studies" / "phase3"
        study2.mkdir(parents=True, exist_ok=True)
        study3.mkdir(parents=True, exist_ok=True)
    try:
        phase2 = root / "phase2"
        calibration1 = args.reference_run.resolve() / "calibration.json"
        base = Config(methods=["A"], seeds=args.seeds, total_steps=args.total_steps, diagnostics=True)
        configs2 = {"A": base,
                    "A1": replace(base, methods=["A1"], action_dim=2),
                    "A2": replace(base, methods=["A2"], entropy_coef=.01),
                    "A3": replace(base, methods=["A3"], action_dim=2, entropy_coef=.01)}
        configs2 = {m: execution_config(phase2, m, c, args.device) for m, c in configs2.items()}
        load_boundaries(calibration1, base)
        if args.total_steps == 1_000_000:
            destination = phase2 / "jobs" / "A" / "A"
            for seed in args.seeds:
                source = args.reference_run / "A" / f"seed-{seed}"
                target = destination / f"seed-{seed}"
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(source, target)
            verified_records(phase2, {"A": base})
            # Make the copied job a complete CLI suite without touching its source.
            write_json(phase2 / "jobs" / "A" / "config.json", asdict(base))
            write_json(phase2 / "jobs" / "A" / "calibration.json", read_json(calibration1))
        run_jobs(phase2, configs2, calibration1, args.workers)
        records2, _ = archive(phase2, study2, configs2, calibration1, "操作方式・探索設定の比較：行動空間と探索の対照実験")
        write_json(study2 / "data" / "provenance.json", provenance)
        selection = select_settings(records2, configs2)
        write_json(root / "selection.json", selection)
        write_json(study2 / "data" / "selection.json", selection)
        append_report(study2 / "RESULTS.md", ["## 相対評価の比較に用いた共通設定", "",
                      f"事前に定義した選択規則による選択：{selection['selected']}。",
                      f"全5seedの走行基準達成：{selection['qualification_passed']}。",
                      "基準未達なら、後続の軌跡単位の相対評価比較は探索的な比較として扱います。",
                      "Aは報酬項の切り分けの目的報酬のみの実験を再利用しています（100万ステップの本実験）。",
                      "A1/A2/A3を選択するときは個別seedを選ばず、全5seedの結果を使用しました。", ""])
        seal(study2)
        calibration3 = root / "phase3-calibration.json"
        frozen = phase3_calibration(records2, selection, read_json(calibration1))
        if calibration3.exists() and read_json(calibration3) != frozen:
            raise ValueError("軌跡単位の相対評価比較 boundaries would change on resume")
        write_json(calibration3, frozen)
        selected_config = configs2[selection["selected"]]
        common = replace(selected_config, learner="trajectory", epochs=1, methods=["RG"])
        profiles = {"objective": {"RG": replace(common, alpha=0., penalty=0.)},
                    "exclusion": {m: replace(common, methods=[m], alpha=0., penalty=5.)
                                  for m in ("R0", "R1", "R2", "R3")},
                    "combined": {m: replace(common, methods=[m], alpha=2., penalty=5.)
                                 for m in ("R0", "R1", "R2", "R3")}}
        profiles = {profile: {m: execution_config(root / "phase3" / profile, m, c, args.device)
                              for m, c in configs.items()} for profile, configs in profiles.items()}
        if args.migrate_device:
            migration = []
            for profile, configs in profiles.items():
                for method, config in configs.items():
                    if config.device != args.device:
                        continue
                    for seed in config.seeds:
                        checkpoint = root / "phase3" / profile / "jobs" / method / method / f"seed-{seed}" / "checkpoint.pt"
                        if checkpoint.exists():
                            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                            if saved["steps"] < config.total_steps:
                                migration.append({"profile": profile, "method": method, "seed": seed,
                                                  "steps": saved["steps"], "from_device": saved["config"].get("device", "cpu"),
                                                  "to_device": args.device,
                                                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
                        else:
                            migration.append({"profile": profile, "method": method, "seed": seed,
                                              "steps": 0, "from_device": "not_started", "to_device": args.device})
            write_json(root / "device-transition.json", {
                "requested_at": datetime.now(timezone.utc).isoformat(), "requested_device": args.device,
                "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                "experiments": migration,
                "note": "Explicit user-requested device migration. CPU/CUDA RNG and arithmetic differ; completed CPU controls are retained. Mixed-device results are descriptive, not bit-identical comparisons."})
        state.update(stage="phase3", selection=selection, requested_device=args.device)
        write_json(root / "status.json", state)
        # Flatten profiles into independent jobs; each still retains its own settings.
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = [executor.submit(run_job, root / "phase3" / profile, method, config, calibration3)
                       for profile, configs in profiles.items() for method, config in configs.items()]
            for future in as_completed(pending):
                future.result()
        tables = {}
        for profile, configs in profiles.items():
            destination = study3 / profile
            destination.mkdir(exist_ok=True)
            _, tables[profile] = archive(root / "phase3" / profile, destination, configs, calibration3,
                                         f"軌跡単位の相対評価比較：軌跡単位PG・{profile}")
            append_report(destination / "RESULTS.md", ["## 解釈", "",
                          "全手法で同じ初期seed、NN、経験数、行動変換、Entropy係数を使用しました。",
                          "GAE・Criticの学習・PPO clipping・標準偏差によるadvantage正規化は使用していません。",
                          "条件付き補正は事後的な平均速度を使用するため、選択バイアスが残ります。",
                          "平均の大小だけでは有意差や運転能力の獲得を結論しません。",
                          f"操作方式・探索設定の比較の走行基準達成：{selection['qualification_passed']}。", ""])
            if (root / "device-transition.json").exists():
                append_report(destination / "RESULTS.md", ["計算デバイスは実験途中で利用者の指示によりCPUからCUDAへ変更しました。",
                              "完了済みCPU対照は保持しています。乱数系列・丸め誤差は一致せず、デバイス差が交絡します。",
                              "切替ステップは [変更記録](data/device-transition.json)、最終デバイスはseed別評価のcheckpoint_deviceを参照してください。", ""])
            diagnostics = read_csv(destination / "data" / "training_diagnostics.csv")
            signal_rows = []
            for method in configs:
                rows = [row for row in diagnostics if row["method"] == method and int(float(row["eligible_episodes"])) > 0]
                signal_rows.append({"method": method, "updated_cohorts": len(rows),
                                    "cohorts_with_failure_signal": sum(float(row["failure_residual_std"]) > 1e-12 for row in rows),
                                    "cohorts_with_auxiliary_signal": sum(float(row["auxiliary_residual_std"]) > 1e-12 for row in rows),
                                    "mean_neighbor_distance": float(np.mean([float(row["neighbor_distance_mean"]) for row in rows])),
                                    "mean_singleton_fraction": float(np.mean([float(row["singleton_fraction"]) for row in rows]))})
            write_csv(destination / "data" / "signal_availability.csv", signal_rows)
            append_report(destination / "RESULTS.md", ["## 学習信号の存在性", "",
                          "| 手法 | 更新コホート | F残差に分散があるコホート | H残差に分散があるコホート | 平均近傍距離 | 平均singleton率 |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |",
                          *[f"| {r['method']} | {r['updated_cohorts']} | {r['cohorts_with_failure_signal']} | {r['cohorts_with_auxiliary_signal']} | {r['mean_neighbor_distance']:.3f} | {100*r['mean_singleton_fraction']:.2f}% |" for r in signal_rows],
                          "", "F/Hの重みが0の条件でも残差の統計は参考値として記録しています。",
                          "分散0はそのコホート内に相対的な信号がないことを示し、他の速度域の安全性は示しません。", ""])
            seal(destination)
        write_json(study3 / "data" / "selection.json", selection)
        write_json(study3 / "data" / "provenance.json", provenance)
        write_json(study3 / "data" / "comparison.json", tables)
        lines = ["# 軌跡単位の相対評価比較：条件付き相対評価の比較結果", "",
                 f"選択設定：{selection['selected']}。操作方式・探索設定の比較の全seed走行基準達成：{selection['qualification_passed']}。", "",
                 "[目的報酬のみの軌跡PG](objective/RESULTS.md) / [排除型のみ](exclusion/RESULTS.md) / "
                 "[補助・排除型](combined/RESULTS.md)", "",
                 "R0は補助・排除項を補正しません。R1は無条件LOO、R2は固定速度帯LOO、R3はK=7近傍です。",
                 "Gは全手法で同じ無条件LOOを使用します。単独グループの補助・排除信号は0です。", "",
                 "## R1との対応seed比較", "",
                 "| 報酬 | 比較 | 前進距離の平均差 | 停止率の平均差 | 前進距離が大きいseed数 |", "| --- | --- | ---: | ---: | ---: |"]
        paired = []
        for profile in ("exclusion", "combined"):
            reference = {r["seed"]: r for r in read_csv(study3 / profile / "data" / "final_evaluations.csv") if r["method"] == "R1"}
            for method in ("R0", "R2", "R3"):
                rows = [r for r in read_csv(study3 / profile / "data" / "final_evaluations.csv") if r["method"] == method]
                dp = [float(r["progress"]) - float(reference[r["seed"]]["progress"]) for r in rows]
                ds = [float(r["stationary_rate"]) - float(reference[r["seed"]]["stationary_rate"]) for r in rows]
                lines.append(f"| {profile} | {method} − R1 | {np.mean(dp):.3f} | {100*np.mean(ds):.2f}pt | {sum(x>0 for x in dp)}/{len(dp)} |")
                paired.extend({"profile": profile, "method": method, "seed": row["seed"],
                               "progress_minus_R1": p, "stationary_minus_R1": s} for row, p, s in zip(rows, dp, ds))
        lines.extend(["", "5seed・固定コース・各100万ステップでの記述的比較です。条件付き推定の選択バイアス、",
                      "近傍距離、singleton率、失敗信号の分散を診断ログと合わせて確認してください。",
                      "失敗経験がない条件で補正の優劣を判断したり、条件付き評価の因果的な有効性を断定したりしません。", ""])
        if (root / "device-transition.json").exists():
            write_json(study3 / "data" / "device-transition.json", read_json(root / "device-transition.json"))
            lines.extend(["CPUからCUDAへの途中変更があるため、計算デバイスの異なる結果を含みます。",
                          "[変更記録](data/device-transition.json)を参照し、デバイスを統一した厳密な比較とは区別してください。", ""])
        (study3 / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
        write_csv(study3 / "data" / "paired_differences.csv", paired)
        seal(study3)
        summary = ["# CarRacing：報酬・探索・相対評価の比較結果", "", "報酬項・探索設定・相対評価の比較と集計が完了しました。", "",
                   "- [報酬項の切り分け](reward_ablation/RESULTS.md)",
                   "- [操作方式・探索設定の比較](exploration_ablation/RESULTS.md)",
                   "- [軌跡単位の相対評価比較](trajectory_comparison/RESULTS.md)", "",
                   "実験完了は研究仮説の成立を意味しません。操作方式・探索設定の比較の走行基準未達や、軌跡単位の相対評価比較で失敗信号が",
                   "不足していた場合も、その制限を残したまま記録しています。", ""]
        summary.extend(["## 検証した内容", "",
                        "報酬項の切り分けでは、BとEは全5seedで学習ログ・最終方策が一致し、補助報酬による停止と整合する結果でした。",
                        "排除型のみのFはAより学習中の失敗が減りましたが、最終停止率はほぼ同じでした。", "",
                        f"操作方式・探索設定の比較の選択設定は{selection['selected']}、全seed走行基準達成は{selection['qualification_passed']}です。",
                        "設定選択に使ったseedと同じ5seedでの比較であり、未知seedや未知コースへの汎化は未検証です。", "",
                        "軌跡単位の相対評価比較ではGのみの軌跡PG、G−5F、G+2H−5Fを比較しました。PPOと軌跡PGの絶対性能差を",
                        "条件付き補正の効果とは解釈せず、軌跡PG内のR0/R1/R2/R3の対応seed比較で評価します。", "",
                        "| 報酬設定 | 手法 | 平均前進距離 | 平均停止率 | 学習中の失敗 |", "| --- | --- | ---: | ---: | ---: |"])
        for profile, table in tables.items():
            for row in table:
                summary.append(f"| {profile} | {row['method']} | {row['progress']:.3f} | {100*row['stationary_rate']:.2f}% | {row['training_failures']} |")
        summary.extend(["", "実験は固定重み・固定コース・所定経験数の最初の比較です。自動減衰、動的制約化、",
                        "Meta-Gradient、成功予測Critic、画像学習、コース汎化は今回の対象外です。", ""])
        if args.total_steps == 1_000_000 and args.seeds == [0, 1, 2, 3, 4]:
            # Keep the reviewed research report separate from generated summaries.
            (STUDIES / "RUN_SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
        state.update(complete=True, stage="complete", finished_at=datetime.now(timezone.utc).isoformat(),
                     phase2_report=str(study2 / "RESULTS.md"), phase3_report=str(study3 / "RESULTS.md"))
        write_json(root / "status.json", state)
        write_json(root / "completion.json", state)
        print("操作方式・探索設定の比較 and 軌跡単位の相対評価比較 complete; reports archived", flush=True)
    except BaseException as error:
        state.update(complete=False, stage="failed", error=f"{type(error).__name__}: {error}")
        write_json(root / "status.json", state)
        raise


if __name__ == "__main__":
    main()
