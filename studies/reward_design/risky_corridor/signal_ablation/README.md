# 報酬成分の推定・信用割当・PPOクリッピング

通常の合成報酬PPOと、目的GAE＋軌跡単位の失敗LOOで停止から回復した方式との差を調べます。目的と失敗の報酬関数・環境を維持し、処理方法を比較します。

実行状況：125通りの同一Rollout診断と25条件の学習・集計・検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

| 手法 | Critic・失敗信号 | PPOクリッピング |
| --- | --- | --- |
| B0 | 合成Critic・合成GAE | 合成 |
| B1 | 独立した目的／失敗Critic・成分別GAE | 合成 |
| B2 | B1と同じ | 個別 |
| B3 | 目的Critic／GAE・軌跡単位の無条件失敗LOO | 合成 |
| B4 | B3と同じ | 個別 |

設定は[config.toml](config.toml)。各120更新、5seed、128並列環境、Actorは9次元MLP64×64、Criticは残り時間を追加した10次元、GAE λ=0.95、失敗重み20です。補助報酬・条件付き補正・射影は使用しません。

全方式で合成Advantageの標準偏差（下限0.01、平均引きなし）を使います。ActorとCriticのAdam、勾配クリップは独立です。これらが異なる従来の通常PPO/R1は履歴対照として扱います。B1/B2は各成分のMSEを重みなしで学習し、二つのCriticをまとめてクリップします。

勾配診断では共通のActor・Rollout・参照価値を使い、更新前後の成分勾配、クリッピング、実際のAdam差分を記録します。履歴checkpointにAdamモーメントはないため、新規Optimizerを用いる介入です。B0の参照成分と実際の合成Advantageとの差は残差として明示します。詳しい観測可能性の限界は結果にも記載します。

リポジトリ直下から、CUDAが利用できるPython環境で実行します。出力先は新規ディレクトリを指定してください。

```powershell
$env:PYTHONPATH = "lab/src;."
uv run --project lab python studies/reward_design/risky_corridor/signal_ablation/run_experiment.py --mode paired --output runs/corridor-signal-ablation/paired
uv run --project lab python studies/reward_design/risky_corridor/signal_ablation/verify_results.py --input runs/corridor-signal-ablation/paired
uv run --project lab python studies/reward_design/risky_corridor/signal_ablation/run_experiment.py --mode train --output runs/corridor-signal-ablation/train
uv run --project lab python studies/reward_design/risky_corridor/signal_ablation/verify_results.py --input runs/corridor-signal-ablation/train
uv run --project lab python studies/reward_design/risky_corridor/signal_ablation/analyze_results.py --paired runs/corridor-signal-ablation/paired --train runs/corridor-signal-ablation/train --history runs/corridor-penalty-retest/retest --output runs/corridor-signal-ablation/analysis
```

`paired`には前回の`runs/corridor-penalty-retest/retest/checkpoints/`が必要です。公開された集計だけでは過去方策の介入評価を再実行できません。独立した新規学習は`train`だけで実行できます。WindowsでPyTorch DLLが実行できない場合、CUDAを確認したWSL環境で同じスクリプトを実行できます。CPUへの自動切り替えは行いません。

NPZの全勾配・更新差分・checkpointと大きな生ログはruns/に保存し、Gitに含めません。公開対象は読みやすい報告書・小さい集計CSV・図・入力ハッシュです。追加の正規化／勾配クリップ対照が必要かは、本比較の結果と分けて記述します。
