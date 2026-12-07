# E1の目的・失敗勾配とbaseline選択

報酬による局所的な前進抑制、勾配推定の偏り・分散、Adamの更新方向、有限幅の方策変化を区別して検証します。

実行状況：固定6方策の診断、baseline30条件、事前判定に応じた処理と全結果の検証を完了しました。条件付き・射影の60条件も実施しました。[研究結果](results/RESULTS.md)を参照してください。

E1のσ=.8rad/s、目的GAE=.95、失敗重み20、120更新、5seedを使います。baseline比較は次の6方式です。

| 手法 | 失敗信号 |
| --- | --- |
| M0 | MC＋状態baseline（C1） |
| M1 | MC（baselineなし） |
| M2 | MC＋軌跡LOO（C4） |
| M3 | 状態と軌跡のbaselineをβ=.5で混合 |
| M4 | 独立バッチの勾配分散からβを推定 |
| M5 | 失敗0件時に失敗GAEのActor信号を0（C5） |

30条件中、M0/M2/M5の15条件は前のE1比較との更新一致と設定・hashを検証して再利用します。M4は各更新に独立8×128エピソードを追加し、主学習とは別に経験数・実行ステップ・標本失敗数を計上します。同じ更新数での比較を、同じ総経験数での比較とは呼びません。

固定方策診断は代表seed0の初期、C1の20/120更新、C4の20/120更新、C5の120更新を使います。参照は独立4×16,384件、baselineは独立4,096件、推定器は256×128件、診断用β校正は別の32×128件です。参照・推定器のコース配分を一致させます。目的・失敗・合成勾配、実際のAdam差分、独立した更新前後評価を記録します。診断ではクリッピングなしのscore勾配と、PPOでの実更新を別に扱います。

条件付き補正・射影へ進む規則は、ある固定方策で全4参照反復のgG·gJが負、かつ交差反復の内積推定＋2×jackknife SEも負であることです。正式な95%保証や多重比較検定ではなく、結果を見る前に固定した実行条件です。

条件を満たした場合のみ、U=無条件LOO、Q=同一コース内の平均速度7近傍LOO、P=目的成分に対する排除成分の射影を重み1/5/10/20×5seedで比較します（60条件、新規55・共有対照5）。条件付き評価による選択バイアスと、Adam後の非干渉・安全性の保証がないことは残ります。共有対照を独立条件として重複計上しません。

CUDA環境でリポジトリ直下から実行します。出力先は新規パスを使います。

```powershell
$env:PYTHONPATH = "lab/src;."
uv run --project lab python studies/reward_design/risky_corridor/e1_baselines/run_experiment.py --mode pilot --output runs/corridor-e1-baselines/pilot
uv run --project lab python studies/reward_design/risky_corridor/e1_baselines/run_experiment.py --mode diagnostics --output runs/corridor-e1-baselines/diagnostics
uv run --project lab python studies/reward_design/risky_corridor/e1_baselines/run_experiment.py --mode baselines --output runs/corridor-e1-baselines/baselines
```

`diagnostics/diagnostics/gate.json`の条件が成立した場合のみ、`--mode conditional --output runs/corridor-e1-baselines/conditional`を実行します。各出力は`verify_results.py --input <出力先>`で検証できます。検証JSONを`runs/corridor-e1-baselines/{mode}_verification.json`に保存した後、集計します。

```powershell
uv run --project lab python studies/reward_design/risky_corridor/e1_baselines/analyze_results.py --input runs/corridor-e1-baselines --output runs/corridor-e1-baselines/analysis
```

CUDA不在時はエラーにし、CPUへ自動切り替えません。WindowsのDLL制限がある場合は、CUDA動作を確認したWSLで同じスクリプトを実行できます。大きいrawベクトル・checkpointはruns/に保存し、Gitには小さい集計・図・報告書・hashを収録します。
