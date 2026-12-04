# 失敗Critic・GAE・軌跡baselineと正規化の切り分け

C0〜C5と2種類の正規化、計60条件（各120更新、5seed）を比較しました。50条件は新規CUDA学習、動的正規化のC0/C4計10条件は処理の完全一致を確認してB1/B3から再利用しました。条件付き補正・射影・補助報酬は使用しません。

## 結果

dynamic：C0=0/5seed、C1=5/5seed、C2=5/5seed、C3=5/5seed、C4=5/5seed、C5=5/5seedが前進基準を満たしました。
dynamicでは、LOOなしのC3も走行を獲得しており、LOOは最終的な走行獲得の必要条件ではありません。
dynamicでは、失敗Criticを残してλを1に変えたC1がC0と異なる結果になりました。ただしAdvantageだけでなく失敗Criticの学習targetもMCに変化します。
dynamicでは、失敗0件バッチのActor信号だけを0にするC5で走行を獲得しました。これは診断的介入で、安全性保証ではありません。
fixed：C0=0/5seed、C1=5/5seed、C2=5/5seed、C3=5/5seed、C4=5/5seed、C5=5/5seedが前進基準を満たしました。
fixedでは、LOOなしのC3も走行を獲得しており、LOOは最終的な走行獲得の必要条件ではありません。
fixedでは、失敗Criticを残してλを1に変えたC1がC0と異なる結果になりました。ただしAdvantageだけでなく失敗Criticの学習targetもMCに変化します。
fixedでは、失敗0件バッチのActor信号だけを0にするC5で走行を獲得しました。これは診断的介入で、安全性保証ではありません。

決定論的評価は各seed200エピソード。数値は平均±seed間標準偏差です。停止時間割合と停止方策のseed割合は異なります。

### dynamic

| 手法 | 前進距離 | 停止時間割合 | 逸脱率 | 前進基準35以上 |
| --- | --- | --- | --- | --- |
| C0 | 0.000 ± 0.000 | 100.00% | 0.00% | 0/5 |
| C1 | 72.183 ± 1.708 | 0.00% | 0.00% | 5/5 |
| C2 | 73.603 ± 0.784 | 0.00% | 0.00% | 5/5 |
| C3 | 72.933 ± 0.765 | 0.00% | 0.00% | 5/5 |
| C4 | 73.043 ± 0.935 | 0.00% | 0.00% | 5/5 |
| C5 | 73.607 ± 0.219 | 0.00% | 0.00% | 5/5 |

### fixed

| 手法 | 前進距離 | 停止時間割合 | 逸脱率 | 前進基準35以上 |
| --- | --- | --- | --- | --- |
| C0 | 0.000 ± 0.000 | 100.00% | 0.00% | 0/5 |
| C1 | 70.729 ± 1.195 | 0.00% | 0.00% | 5/5 |
| C2 | 73.123 ± 0.508 | 0.00% | 0.00% | 5/5 |
| C3 | 70.411 ± 0.679 | 0.00% | 0.00% | 5/5 |
| C4 | 70.993 ± 0.554 | 0.00% | 0.00% | 5/5 |
| C5 | 73.171 ± 0.409 | 0.00% | 0.00% | 5/5 |


![学習曲線：seed平均と標準偏差](learning_curves.png)

確率的評価を含む全値は[最終集計](final_summary.csv)、seed別・途中評価は[evaluation.csv](evaluation.csv)にあります。上の成功判定は前進基準であり、一般の安全性や未知条件への汎化の保証ではありません。

## 制御した差分

| 手法 | 失敗Critic | 失敗λ | Actor失敗Advantage |
| --- | --- | --- | --- |
| C0 | あり | .95 | 通常GAE |
| C1 | あり | 1 | 残り失敗return − 状態価値 |
| C2 | なし | .95 | 失敗までの時間で減衰 |
| C3 | なし | 1 | エピソード失敗F |
| C4 | なし | 1 | F − 他エピソードの平均F |
| C5 | あり | .95 | C0、ただし全バッチ失敗0件ならActor信号0 |

目的Criticと目的GAE λ=.95、失敗重み20、合成クリッピング、独立Actor/Critic Adamと勾配clip .5を共通にしました。C1の失敗CriticはMC target、C0/C5はGAE targetで学習します。C5はActorの失敗信号だけを0にし、Criticは通常どおり学習します。

dynamicは合成Advantageの標準偏差（下限.01、平均引きなし）。fixedは全方式・全seed・全更新で1.0です。固定値は結果を見て選ばず、報酬単位のまま比較するため事前に設定しました。固定値の網羅的な感度分析ではありません。Entropyとの相対スケール、clip、Adamの経路への影響も含む対照です。

C0とC4の再利用は、CPU/CUDAで同じデータ・RNG・更新後全パラメータがそれぞれB1/B3と完全一致するテスト、設定・実行runtime・元データmanifestの照合を条件にしました。元データの識別子とhashをprovenanceに残し、新規学習として数えません。

## 同じRolloutでの診断と独立した評価

初期方策と、B1/B3の各seedで最初に失敗0件を観測したバッチを使用しました。過去ログと失敗件数・前進量を照合しながら学習を再実行し、そのバッチを収集した直前のActorとCriticを復元しました。これは「初めて0件を観測したバッチ」であり、その後も失敗が発生しないことを意味しません。15の元方策・データを12方式で処理し、180通りの勾配・Adam更新診断を実施しています。

元方策ごとに同じ参照価値と同じRolloutを使用します。制御された1回の更新には全方式で新しいAdamを使い、過去のOptimizerモーメントを継続しません。1回とは4epochのPPO更新です。更新前後の勾配、clip fraction、実際のΔθと勾配内積を保存・検証しました。

学習用とは独立した環境・ノイズseedで、各1,000エピソードの決定論的／確率的評価を更新前後に行いました。前後には共通乱数を使います。以下は確率的評価の変化量を5seed平均したものです。目的の改善と失敗率の変化は同時に評価してください。

| 元方策・データ | 正規化 | 手法 | 前進距離の変化 | 逸脱率の変化 |
| --- | --- | --- | --- | --- |
| B1_first_zero | dynamic | C0 | -0.1864 | +0.120pt |
| B1_first_zero | dynamic | C1 | +0.0229 | -0.120pt |
| B1_first_zero | dynamic | C2 | +0.1331 | +0.760pt |
| B1_first_zero | dynamic | C3 | +0.1331 | +0.760pt |
| B1_first_zero | dynamic | C4 | +0.1331 | +0.760pt |
| B1_first_zero | dynamic | C5 | +0.1331 | +0.760pt |
| B1_first_zero | fixed | C0 | -0.2052 | -0.020pt |
| B1_first_zero | fixed | C1 | +0.0328 | -0.100pt |
| B1_first_zero | fixed | C2 | +0.1621 | +0.820pt |
| B1_first_zero | fixed | C3 | +0.1621 | +0.820pt |
| B1_first_zero | fixed | C4 | +0.1621 | +0.820pt |
| B1_first_zero | fixed | C5 | +0.1621 | +0.820pt |
| B3_first_zero | dynamic | C0 | +0.7039 | +2.340pt |
| B3_first_zero | dynamic | C1 | +0.7039 | +2.340pt |
| B3_first_zero | dynamic | C2 | +0.7039 | +2.340pt |
| B3_first_zero | dynamic | C3 | +0.7039 | +2.340pt |
| B3_first_zero | dynamic | C4 | +0.7039 | +2.340pt |
| B3_first_zero | dynamic | C5 | +0.7039 | +2.340pt |
| B3_first_zero | fixed | C0 | +0.7387 | +2.640pt |
| B3_first_zero | fixed | C1 | +0.7387 | +2.640pt |
| B3_first_zero | fixed | C2 | +0.7387 | +2.640pt |
| B3_first_zero | fixed | C3 | +0.7387 | +2.640pt |
| B3_first_zero | fixed | C4 | +0.7387 | +2.640pt |
| B3_first_zero | fixed | C5 | +0.7387 | +2.640pt |
| initial | dynamic | C0 | -0.7970 | -39.540pt |
| initial | dynamic | C1 | -0.4877 | -25.940pt |
| initial | dynamic | C2 | -0.7970 | -39.540pt |
| initial | dynamic | C3 | -0.4877 | -25.940pt |
| initial | dynamic | C4 | -0.3060 | -33.720pt |
| initial | dynamic | C5 | -0.7970 | -39.540pt |
| initial | fixed | C0 | -0.7958 | -39.000pt |
| initial | fixed | C1 | -0.5224 | -25.760pt |
| initial | fixed | C2 | -0.7958 | -39.000pt |
| initial | fixed | C3 | -0.5224 | -25.760pt |
| initial | fixed | C4 | -0.3129 | -34.460pt |
| initial | fixed | C5 | -0.7958 | -39.000pt |

[独立評価の全値](independent_evaluation.csv)と[集計](independent_evaluation_summary.csv)、[勾配診断](paired_gradients.csv)を公開しています。失敗0件は有限件数での観測であり、真の失敗率0や安全保証ではありません。

## 解釈の範囲

失敗0件バッチでも、C0/C1の価値予測由来のAdvantageが非ゼロであること自体は理論上の誤りではありません。C5は観測されなかった危険性を無視し得る、一般に不偏ではない診断的介入です。C3/C4の理想的な軌跡方策勾配のbaseline不変性も、実際のPPO・正規化・可変長ステップ平均での同値を保証しません。

MC目的参照との内積は同じRolloutの実行ステップ平均に基づく局所診断で、エピソード単位の不偏な期待勾配とは主張しません。実際の更新はEntropy・複数minibatch・Adamも含みます。更新後の勾配はPPO surrogateであり、真の目的変化は独立評価でも確認しました。cosineはgradient_cosine_defined列で未定義を区別します。失敗Critic未使用の条件では、そのRMSEを学習精度として解釈しません。

期間別の勾配ノルム比、正規化係数、加速度、失敗0件時の信号は[期間集計](period_summary.csv)に保存しました。[dynamicの全更新診断](training_diagnostics_dynamic.csv)と[fixedの全更新診断](training_diagnostics_fixed.csv)は小さい列集合だけを収録しています。大きい勾配・Δθ・checkpointはローカルruns/に保存します。

## 実行・再現

新規学習の条件別時間合計は65.2分。実デバイスはcuda:0（NVIDIA RTX A2000）、PyTorch 2.14.0+cu130、128並列です。60条件の全7,200更新、全checkpoint、入力／出力hash、有限値、保存したAdam差分と内積の再計算を検証しました。新規実行は50×120=6,000更新で、再利用分1,200更新と区別します。更新予算は共通ですが、早期終了により実行ステップ数は異なります。

設定と実行手順は[README](../README.md)、識別子・入力hash・実行記録は[provenance.json](provenance.json)、検証は[verification.json](verification.json)を参照してください。これらの結果は固定された小規模環境の比較であり、原因を単一要因に断定したり、他環境への一般化を保証したりしません。
