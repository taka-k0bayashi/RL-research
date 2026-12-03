"""Run the reward-only controls, then archive evidence and write a result report."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive(run, study):
    report = json.loads((run / "comparison.json").read_text(encoding="utf-8"))
    if not report["complete"]:
        raise ValueError("報酬項の切り分け has unfinished experiments; no completed report will be written")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    data = study / "data"
    data.mkdir(parents=True, exist_ok=True)
    final, curves, diagnostics, training = [], [], [], []
    with gzip.open(data / "training_episodes.csv.gz", "wt", encoding="utf-8", newline="") as file:
        writer = None
        for method in config["methods"]:
            for seed in config["seeds"]:
                directory = run / method / f"seed-{seed}"
                final.append(json.loads((directory / "summary.json").read_text(encoding="utf-8")))
                curves.extend({"method": method, "seed": seed, **row}
                              for row in read_csv(directory / "evaluation.csv"))
                path = directory / "diagnostics.csv"
                if path.exists():
                    diagnostics.extend({"method": method, "seed": seed, **row} for row in read_csv(path))
                rows = read_csv(directory / "episodes.csv")
                steps = sum(int(row["length"]) for row in rows)
                if steps != config["total_steps"]:
                    raise ValueError(f"Step budget mismatch: {directory}")
                training.append({"method": method, "seed": seed, "steps": steps,
                                 "episodes": len(rows), "failures": sum(float(r["failure_rate"]) for r in rows)})
                for row in rows:
                    record = {"method": method, "seed": seed, **row}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
    write_csv(data / "final_evaluations.csv", final)
    write_csv(data / "evaluation_curves.csv", curves)
    write_csv(data / "training_summary.csv", training)
    if diagnostics:
        write_csv(data / "training_diagnostics.csv", diagnostics)
    for name in ("config.json", "calibration.json", "references.json", "comparison.json", "comparison.csv"):
        shutil.copy2(run / name, data / name)
    figures = study / "figures"
    figures.mkdir(exist_ok=True)
    shutil.copy2(run / "comparison.png", figures / "comparison.png")
    lines = ["# 報酬項の切り分け：報酬の対照実験結果", "", "全実験が完了しました。A/Bは既存runの再利用、E/Fは追加学習です。",
             "条件は [README](README.md) と [保存設定](data/config.json) を参照してください。", "",
             "## 最終評価", "", "5seedの平均と標本標準偏差です。停止率は%表示、±はポイントです。", "",
             "| 手法 | 前進距離 | 停止率 | コースアウト率 |", "| --- | ---: | ---: | ---: |"]
    for row in report["methods"]:
        lines.append(f"| {row['method']} | {row['progress_mean']:.3f} ± {row['progress_std']:.3f} "
                     f"| {100*row['stationary_rate_mean']:.2f} ± {100*row['stationary_rate_std']:.2f}% "
                     f"| {100*row['failure_rate_mean']:.2f}% |")
    equivalence = report["E_B_equivalence"]
    identical = [seed for seed, result in equivalence.items() if all(result.values())]
    lines.extend(["", "## EとBの同一性", "",
                  f"学習エピソードCSVと最終方策の全テンソルがともに一致したseed：{', '.join(identical) or 'なし'}。",
                  "これは失敗が観測されない経路でλを0にした対照であり、環境全般で失敗コストが無意味という意味ではありません。",
                  "", "## 学習中の失敗", "", "| 手法 | コースアウト件数 |", "| --- | ---: |"])
    for method in config["methods"]:
        failures = sum(r["failures"] for r in training if r["method"] == method)
        lines.append(f"| {method} | {int(failures)} |")
    lines.extend(["", "## 解釈上の制限", "",
                  "Fの失敗件数と最終停止率を合わせて、失敗経験の後に停止へ向かうかを評価します。",
                  "この表だけで学習中の時間的な因果関係や探索機構の原因を確定することはできません。",
                  "A/Bの過去のKL・勾配・entropyの時系列は保存されておらず、E/Fの追加ログで代用したと断定しません。",
                  "探索や行動空間の変更、条件付き方策勾配の改良はこの対照実験とは別の検証課題です。", "",
                  "![評価の比較](figures/comparison.png)", "",
                  "[seed別最終評価](data/final_evaluations.csv) / [学習診断ログ](data/training_diagnostics.csv) / "
                  "[比較と同一性検証](data/comparison.json)", ""])
    (study / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    readme = study / "README.md"
    if readme.exists():
        contents = readme.read_text(encoding="utf-8")
        contents = re.sub(r"<!-- reward-ablation-status -->.*?<!-- /reward-ablation-status -->",
                          "<!-- reward-ablation-status -->\n報酬項の切り分けの全学習が完了しました。[実験結果](RESULTS.md)を参照してください。\n<!-- /reward-ablation-status -->",
                          contents, flags=re.S)
        readme.write_text(contents, encoding="utf-8")
    manifest = {"complete": True, "source_run": str(run),
                "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in data.iterdir() if path.is_file() and path.name != "manifest.json"}}
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"報酬項の切り分け complete; report={study / 'RESULTS.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/car-racing-phase1"))
    parser.add_argument("--reference-run", type=Path, default=Path("runs/car-racing-B-seed0"))
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    study = Path(__file__).resolve().parent
    if not args.archive_only:
        command = [sys.executable, "-u", "-m", "rl_lab.car_racing_research", "train",
                   "--config", "experiments/car_racing_reward_ablation.toml", "--output", str(args.run_dir)]
        if args.run_dir.exists():
            command.extend(["--continue-suite", "--calibration", str(args.run_dir / "calibration.json")])
        else:
            command.extend(["--reference-run", str(args.reference_run), "--calibration",
                            str(args.reference_run / "calibration.json")])
        subprocess.run(command, check=True)
    archive(args.run_dir, study)


if __name__ == "__main__":
    main()
