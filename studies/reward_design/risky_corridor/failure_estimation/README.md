# 失敗Critic・GAE・軌跡baselineの比較

成分別GAEでは停止し、軌跡単位の失敗LOOでは走行を獲得した[前の比較](../signal_ablation/results/RESULTS.md)を受け、失敗Critic・時間的信用割当・baselineのどれが関与したかを切り分けます。

実行状況：60条件（新規50・再利用10）の比較と、180通りの事前診断・360通りの独立評価を検証しました。[研究結果](results/RESULTS.md)を参照してください。

| 手法 | 失敗Critic | 失敗GAE λ | baseline・例外 |
| --- | --- | --- | --- |
| C0 | あり | .95 | 状態価値 |
| C1 | あり | 1 | 状態価値 |
| C2 | なし | .95 | なし |
| C3 | なし | 1 | なし |
| C4 | なし | 1 | 軌跡単位の無条件LOO |
| C5 | あり | .95 | 失敗0件バッチではActor失敗信号だけ0 |

環境・Actor・目的Critic・目的GAE .95を維持します。失敗重み20、120更新、5seed、合成クリッピング、独立Actor/CriticのAdam・勾配クリップも共通です。C1の失敗CriticはMC target、C0/C5はGAE targetを使います。C5のCritic学習は中断しません。

正規化は、従来の合成Advantage標準偏差（下限.01、平均引きなし）と、全条件共通の固定値1.0を比較します。固定値は結果を見て選ばず、報酬の元の単位を使う対照として事前設定しました。詳細は[config.toml](config.toml)。補助報酬・条件付き補正・射影は使用しません。

動的正規化のC0/C4は既存B1/B3との更新の完全一致と設定・raw manifestを検証して再利用します。60条件のうち新規学習は50条件です。既存データがない場合は、先に前の比較を再実行する必要があります。

事前診断では初期方策と、B1/B3で最初に失敗0件を観測したバッチを再現します。全方式が同じデータ・予測値を使い、新しいAdamで1回（4epoch）更新します。学習とは独立の1,000エピソード評価で更新前後を測定します。最初に失敗0件を観測したことは、その後も失敗しないことを意味しません。

CUDAが動くPython環境でリポジトリ直下から実行します。出力先には新規パスを使います。

```powershell
$env:PYTHONPATH = "lab/src;."
uv run --project lab python studies/reward_design/risky_corridor/failure_estimation/run_experiment.py --mode paired --output runs/corridor-failure-estimation/paired
uv run --project lab python studies/reward_design/risky_corridor/failure_estimation/verify_results.py --input runs/corridor-failure-estimation/paired
uv run --project lab python studies/reward_design/risky_corridor/failure_estimation/run_experiment.py --mode train --output runs/corridor-failure-estimation/train
uv run --project lab python studies/reward_design/risky_corridor/failure_estimation/verify_results.py --input runs/corridor-failure-estimation/train
```

検証結果を`runs/corridor-failure-estimation/{training,paired}_verification.json`に保存後、集計します。

```powershell
uv run --project lab python studies/reward_design/risky_corridor/failure_estimation/analyze_results.py --train runs/corridor-failure-estimation/train --paired runs/corridor-failure-estimation/paired --output runs/corridor-failure-estimation/analysis
```

`pilot`は12条件×3更新、`paired-pilot`は1seed・100エピソードの評価による実行経路の確認用で、本比較には混ぜません。CUDA不在時はエラーにし、CPUへ自動切り替えません。WindowsのPyTorch DLLが制限される場合は、CUDA動作を確認したWSLで同じスクリプトを実行できます。

全ベクトル・checkpoint・大きい生ログはruns/に保存します。研究報告には小さい集計CSV・図・入力hashのみを収録します。C5は安全性保証のない診断的介入です。LOOとbaselineなしの理想的な軌跡勾配の同値も、実際のPPO更新での同値を意味しません。
