# PBRSの学習促進と補助価値・GAEの作用

実行状況：P0〜P5の比較と同一Rollout診断・集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

疎なゴールタスクでPBRSが学習を促した原因を、補助CriticとActorに渡すGAEで分けます。物理環境・目的GAE=.95・9次元Actor・10次元Criticを維持し、補助の重み2、120更新＋40更新、seed30〜34を固定します。

| ID | 補助Critic | Actor補助GAE |
| --- | --- | --- |
| P0 | 補助なし | — |
| P1 | 学習 | .95 |
| P2 | 学習 | 1 |
| P3 | 0固定 | .95 |
| P4 | 0固定 | 1 |
| P5 | 解析的−Phi | .95 |

P0/P1の既存S0/S2重み2を更新の数値一致と設定照合の後に再利用します。新規20経路、再利用10経路、計30条件です。P1/P2ではCriticの学習target λ=.95を固定してActor側のλだけを変更します。P3〜P5は補助Criticを学習しません。全方式で121更新以降は補助重み0、Optimizerは継続します。

Phi=clip(s/60,0,1)、すべての終端でPhi=0です。P5は完全状態の解析的な値を使う診断用oracleであり、進行位置を観測しないNNによる推定ではありません。実GAEの残差2e−6未満を確認して解析的に0の補助信号を0にし、P0とのActor・目的Critic更新の一致を検証します。

## 同一Rollout診断

既存P1の初期・20・120更新時点×全5seedで各128エピソードを収集し、同じデータをP0〜P5で処理します。時間和・エピソード平均の成分別勾配と、PPOの初回勾配のスケールを分けます。norm・cos・目的勾配と合成方向の内積・実際のAdam変化を記録します。各方式を同じモデル・同じ空のOptimizer・同じminibatch乱数から更新し、共通乱数の1,000件で更新前後の実性能を評価します。

歴史的Adam状態は保存されていないため、診断を歴史的な更新の完全再現とは呼びません。1パネルの収集と前評価は6方式で共有し、新たに発生した経験・失敗を重複計上しません。

## 評価と範囲

到達率・AUC・80%到達までの主学習経験・補助除去後の性能、学習された補助価値と−PhiのRMSE、Actorの補助信号・探索分散・実更新を保存します。λ=1では不偏な理想方策勾配の性質があっても、有限標本のPPO更新まで同値とは仮定しません。

`oracle_value_rmse`は保存された補助NNの出力と−Phiとの差です。NNを使わないP3〜P5では、Actorが実際に使う0固定値や解析値の誤差を表す列ではありません。P5の相殺は`raw_auxiliary_max`とP0との更新一致で検証します。

進行位置をCriticへ追加する2×2、checkpointからの除去時期、補助Criticの学習速度調整、排除項との統合は後続の研究です。今回は最優先のP0〜P5と同一Rollout診断のみを実施します。

## 再現

CUDAと既存の疎報酬実験のcheckpointが必要です。CPUへの自動切替はありません。重いモデル・勾配・差分はruns、小さい研究集計はresultsに置きます。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_pbrs_mechanism -v
python -m studies.reward_design.risky_corridor.pbrs_mechanism.run_experiment --method P3 --seed 30 --output runs/corridor-pbrs-mechanism/example
python -m studies.reward_design.risky_corridor.pbrs_mechanism.verify_results --input runs/corridor-pbrs-mechanism/example
```
