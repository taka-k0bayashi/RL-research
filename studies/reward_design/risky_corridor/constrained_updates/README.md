# E1の自動重み・制約付き更新と固定速度技能

失敗ペナルティによる局所的な前進抑制を確認した後、重みの決定、方策の実更新、安全制約、同速度の旋回技能を分けて比較します。補助報酬と新しいbaseline方式は追加しません。

実行状況：適用対象の実験・検証・集計を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 学習方式

| ID | 方式 | 主な設定 |
| --- | --- | --- |
| A0 | 無条件LOO・固定重み20 | 既存U20の5seedを再利用 |
| A1 | 臨界重みの自動調整 | 希望上限20、ρ=.9、上昇平滑化.2、不確実時0 |
| A2 | 生勾配の射影 | 既存P20の5seedを再利用 |
| A3 | Primal-Dual | λ初期0、双対学習率1、上限100 |
| A4 | CPO型 | 経験的KL Hessian、CG12回、damping=.001 |
| A5 | Adam候補全体の制約付き射影 | 単位計量、目的MC・失敗MCの2半空間 |

E1の外乱σ=.8、Actor9次元MLP64×64、目的GAE=.95、時間付き目的Critic、120更新、128並列環境、seed0〜4を固定します。新しい方式は全て軌跡失敗MC＋無条件LOOを使い、失敗Criticを追加しません。

A1は`||gG||²/(gG·gF)`の上限を、全128軌跡と分離した2部分集合で推定します。2部分集合の符号が不一致・微小勾配なら重み0にし、推定上限の低下は直ちに適用します。この規則は信頼限界ではなく、重みの平滑化や希望上限も設計定数です。MCの目的・失敗勾配は軌跡scoreの時間和をエピソード数で平均します。PPOの目的GAEとMC目的勾配は区別します。

A4は目的GAEで最適化し、軌跡失敗MCでコストの局所制約を作ります。A5は4epochのPPO・Adamが作った候補差分を保存し、MC目的の非低下と線形コスト制約を満たす最小距離の更新へ修正します。両立しなければ回復更新へ移り、目的保護を緩めます。

A4/A5は経験的KL≤.001、コストsurrogate、回復時以外の目的surrogate非低下を確認し、独立1,000エピソードの候補評価で採否を決めます。元方策が制約内なら観測コスト≤δ、制約外なら観測コスト低下を要求します。最大2候補を試します。この点推定判定は安全保証ではありません。候補評価の経験数・失敗数は主学習と分けて数えます。最終評価は各seed5,000エピソードで独立に行います。

最初はδ=.05を比較します。A4またはA5の全5seedで確率的評価の前進距離≥35、観測失敗率≤5%が成立した場合だけ、δ=.03と.02へ進みます。各閾値で設計制御器による実現可能性も先に確認します。A0/A2は全閾値で同じ方策を共有し、δに依存しないA1も追加閾値では共有します。共有方策を独立した新規学習として数えません。

## 技能プローブ

既存R0・M5、およびU/Q/Pの重み1・5・10・20について、全5seedを評価します（70方策）。車体速度1/2/3/4.5/6、Actor決定論的・確率的、外乱σ=.8、各1,000エピソードを共通乱数で測定します。加速度を無効化して速度の一致を確認し、逸脱率・有効ステップ中心偏差・前進距離をコース別にも記録します。通常実行時の状態分布と同じになる介入ではありません。

## 再現

CUDA対応Python環境で、リポジトリルートから実行します。WindowsでDLLポリシー制限がある場合も、動作確認済みのCUDA対応Python環境を使います。CPUへの暗黙の切替はありません。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_constrained_updates -v
python studies/reward_design/risky_corridor/constrained_updates/run_experiment.py --mode pilot --output runs/corridor-constrained-updates/pilot
python studies/reward_design/risky_corridor/constrained_updates/run_experiment.py --mode feasibility --output runs/corridor-constrained-updates/feasibility
python studies/reward_design/risky_corridor/constrained_updates/run_experiment.py --mode probes --output runs/corridor-constrained-updates/probes
python studies/reward_design/risky_corridor/constrained_updates/run_experiment.py --mode train --constraint .05 --output runs/corridor-constrained-updates/train5
python studies/reward_design/risky_corridor/constrained_updates/verify_results.py --input runs/corridor-constrained-updates/train5
```

追加閾値の実行条件を満たした場合だけ、同じコマンドで`.03/train3`と`.02/train2`を実行します。出力先は新規ディレクトリを指定してください。既存方策は`runs/corridor-e1-baselines/`と`runs/corridor-bootstrap-audit/aligned/`のhash検証済みcheckpointを使用します。raw checkpointがない場合は、[前の比較](../e1_baselines/README.md)から再現が必要です。

集計には、生出力を検証した後で、`scope.json`に`training_stages`と`lower_decision`、`gate.json`に5%の判定を保存し、`analyze_results.py --input runs/corridor-constrained-updates --output <新規集計先>`を使います。重い勾配配列・checkpointは`runs/`に保持し、研究報告には小さい集計だけを掲載します。

比較手法の出典：[Constrained Policy Optimization (Achiam et al., 2017)](https://proceedings.mlr.press/v70/achiam17a.html)。本実装は有限標本・局所近似のCPO型対照であり、原論文の保証をそのまま主張しません。
