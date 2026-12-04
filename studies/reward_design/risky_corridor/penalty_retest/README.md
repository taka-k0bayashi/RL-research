# Risky Corridor：学習可能な設定での失敗罰と報酬補正

[時間観測・GAEの診断](../learning_diagnostics/results/RESULTS.md)で、目的報酬だけの学習が全5seedで成立しました。
そのため、指定されていた失敗罰の再検証と、合格時のR0〜R4比較を続けます。

実行状況：失敗罰の再検証と、合否に応じて必要な処理・集計・検証を完了しました。[研究結果](results/RESULTS.md)に実施済み条件と未実施の区別を記載しています。

## 共通設定と対照の選択

P01（Criticの時間観測あり、GAE λ=.95）を使います。元の有限ホライズンの価値観測を修正し、
GAE等の変更を最小限にする選択です。最高の実測値だったP11を理由なく選ぶことはしません。
P01は5seed全てで前進の合格条件を満たし、80/100/120更新で維持しました。

環境・目的報酬・停止の許容は変えません。Actorは9次元、Criticだけ残り時間を加えた10次元です。
MLP64×64・Tanh、Adam 3e−4、Entropy係数.001、共通の勾配クリップ.5、PPO clip .2、4epoch、
128並列環境×128ステップ×120更新、seed0〜4です。補助報酬は使いません。
失敗重みは20、R4の失敗制約は.05、双対変数は0から学習率.1で更新します。

| ID | 学習信号 | Criticのターゲット |
| --- | --- | --- |
| R0 | 目的報酬のGAE | 目的return |
| R1 | 目的GAE＋エピソード失敗の無条件LOO | 目的return |
| PPO_standard | ステップ合成報酬G−20Fの単一GAE | 合成return |
| R2 | R1の失敗項をコース・速度帯の条件付きLOOへ変更 | 目的return |
| R3 | R1の失敗Actor勾配の衝突成分を射影 | 目的return |
| R4 | R1の失敗重みをPrimal-Dualで更新 | 目的return |

R1は過去のRisky Corridorと同じ、目的のGAEとエピソード失敗信号を分けた方式です。
通常の合成報酬PPOと同一ではないため、PPO_standardを別の対照として追加しました。
R2の補正単独の差はR1と比較します。PPO_standardとの差には、失敗の信用割当とCriticの違いも含まれます。

R0は同じUbuntu・CUDAで実施済みのP01を再利用します。
新しい学習器のR0分岐とP01の更新が一致することをCPU/CUDAテストで確認しました。
R1とPPO_standardを各5seed実行し、合格時にR2/R3/R4を各5seed追加します。合格時の新規学習は計25条件です。
共通の割当スロット数を揃えますが、逸脱後の吸収時間を除いた実経験数は異なるため、両方を記録します。

## 本比較を開始する条件

各seedで、R1の最終決定論的前進がR0の半分以下、かつ停止時間割合がR0より.2以上増加することを確認します。
全5seedで成立した場合だけ、R2/R3/R4へ進みます。
通常PPOだけで停止しても、R1との違いを条件付き補正の効果と混同しないため、この合格判定を緩めません。
重みを大量探索して停止を強制することもしません。

R0の学習成立は前段の全5seedの結果で確認済みです。
新規条件の初期の成功・失敗数を記録し、R0の初期失敗数と一致することも検証します。
安全で速いフィードバック制御の実現可能性は、同じ環境で実測したD3の前進約71.2926・逸脱0件を対照とします。
旋回技能はR0/R1等について共通の固定車体速度1/2/3/4.5、同じ初期条件、決定論的／元のノイズで別に評価します。
観測された逸脱0件は、安全性の数学的保証ではありません。

## 制限

R1/R2/R3/R4は、失敗信号を各ステップの環境報酬へ繰り返し注入する方式ではありません。
エピソードの信号を実行ステップのPPO surrogateへ掛けます。可変長・クリッピング・有限標本を含むため、
厳密な軌跡Policy Gradientや元の合成報酬の不偏推定器と同一とは主張しません。
R3は生のユークリッド勾配上の射影で、AdamやEntropyを含む実際の更新後の目的非干渉を保証しません。
R4はCPOではなく、有限標本での学習中の制約充足も保証しません。

## 保存と再実行

設定は`config.toml`、学習処理は`learner.py`、実行は`run_experiment.py`、
件数・値・保存方策の検証と合否は`verify_results.py`、集計は`analyze_results.py`です。
全反復のログとNPZはGit外の`runs/`、小さな集計表・図・実行記録は本ディレクトリに保存します。
ignore設定は追加しません。新しいNPZもOptimizer・乱数状態を含む再開用checkpointではありません。

```bash
python -m unittest lab.tests.test_corridor_penalty_retest -q
python studies/reward_design/risky_corridor/penalty_retest/run_experiment.py \
    --output runs/corridor-penalty-repeat/retest --methods R1 PPO_standard \
    --baseline runs/corridor-learning-diagnostics/train
python studies/reward_design/risky_corridor/penalty_retest/verify_results.py \
    --input runs/corridor-penalty-repeat/retest \
    --baseline runs/corridor-learning-diagnostics/train \
    --baseline-report studies/reward_design/risky_corridor/learning_diagnostics/results \
    --gate-output runs/corridor-penalty-repeat/gates.json
# gates.jsonのmain_comparison_authorizedがtrueの場合だけ実行
python studies/reward_design/risky_corridor/penalty_retest/run_experiment.py \
    --output runs/corridor-penalty-repeat/main --methods R2 R3 R4 \
    --baseline runs/corridor-learning-diagnostics/train
```

各出力先は新規のディレクトリを指定します。CUDAが利用できない場合はエラーにします。
R0の再利用には前段P01の方策・評価・ログが必要です。未配布の詳細データについては[保管と再解析](../../../DATA.md)を参照してください。
本比較が未許可なら、集計コマンドから`--main`を省きます。許可時は実際の本比較データを指定します。

```bash
python studies/reward_design/risky_corridor/penalty_retest/analyze_results.py \
    --retest runs/corridor-penalty-repeat/retest --main runs/corridor-penalty-repeat/main \
    --baseline runs/corridor-learning-diagnostics/train \
    --baseline-report studies/reward_design/risky_corridor/learning_diagnostics/results \
    --output runs/corridor-penalty-repeat/analysis
```
