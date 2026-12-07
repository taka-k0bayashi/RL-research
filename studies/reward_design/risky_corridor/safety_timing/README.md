# 安全制約の適用時期・候補評価費用・切り替え判定

技能獲得後の制約付き最適化について、事前学習長、更新幅、候補評価費用、自動切り替えを分けます。新しい報酬補正方式は追加しません。

実行状況：適用対象の実験・検証・集計を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 比較条件

| 条件 | 内容 |
| --- | --- |
| S0〜S5 | R0を0/20/40/60/80/100更新、その後CPOで合計120更新 |
| cold_kl_match | S0と同じ初期方策・乱数でKLだけを.001へ変更 |
| L0〜L3 | 60＋60更新、候補評価0/128/256/1,000件 |
| D0 | 固定60更新で切り替え |
| D1 | 通常実行の観測前進距離≥50で切り替え |
| D2 | 固定速度4.5での観測失敗率≤5%で切り替え |
| D3 | D1とD2の両方を満たしたら切り替え |
| D4 | 技能改善度から訓練制約.9→.05を補間、実施は下記条件付き |
| locked_E1 | 選んだ事前学習長と予算の組み合わせを確認 |
| B0〜B3 | 自転車運動学条件でR0/P10/冷開始CPO/選択済み二段階学習 |

E1は既存環境のまま、σ=.8、128並列環境、KL=.01、seed0〜4、合計120更新です。CPOのActorは目的GAE=.95と軌跡失敗MC＋LOOを使います。候補評価1,000件の更新は前回実装との完全一致をテストします。候補0件はsurrogateのみで採否を決めます。

Sは保存済みR0 checkpointを再利用します。S3は既存T2(KL=.01)の全5seedを共有し、L3/D0も経路が一致する場合は同じ結果を使います。全suffix入口でAdamを初期化し、過去のOptimizer状態や物理状態を連続再開する実験とは区別します。cold_kl_matchは過去のA4と乱数が異なるS0のKL効果を切り分けるための追加5条件です。

## 自動切り替えと事前に定めた判定

既存R0系列を0/20/40/60/80/100/120更新時点で、通常実行と固定速度4.5の各512件で評価します。チェックポイントがある20更新間隔を採用し、例示された10更新間隔からの検出遅れを明示します。最初に成立した時点を固定して後戻りせず、120まで成立しなければR0を終了まで使います。

D1は通常評価、D2は技能評価、D3は両方の必要経験数を各経路に加えます。評価は学習と独立で、既存のprefix/suffixと一致する場合は再学習しません。同じ学習結果の共有であり、独立な確認実験として扱いません。

- 候補予算は、全5seedの前進≥35・観測失敗≤5%、かつL3平均前進の95%以上を満たす最小の予算を選びます。該当なしなら参照予算1,000を維持します。
- D2またはD3が全5seedで同じ両基準とD0平均前進の95%以上を満たした場合だけD4を実施します。
- D4は`k=clip((c0-c(v4.5))/(c0-.05),0,1)`、`δ=.05+(1-k)*.85`を20更新ごとに更新します。`c0≤.05`ならk=1です。推定誤差で制約が再び緩くなる可能性があり、安全性・収束・単調性は保証しません。
- Sの全5seed合格条件から平均前進最大の事前学習長を選び、予算と組み合わせたlocked_E1を確認します。不成立時のfallbackは実施範囲に記録します。同じE1のseedを使う事後選択であり、独立した最適性確認ではありません。

## 別の動力学条件

同じコース・観測・報酬で、直接旋回速度の代わりに`ω=v/L*tan(操舵角)`を使う自転車運動学モデルを追加します。ホイールベース2、最大操舵角.6、外乱σ=.8を固定します。モデルは旋回と速度が結合し、停止時の操舵では向きが変わりません。設計制御器による前進≥35・観測失敗≤5%が全5seedで実現することを確認してから全20経路を実行します。

E1で固定した方式を再学習して再現性を評価するもので、zero-shot転移や外部ベンチマークへの広い汎化ではありません。自転車モデルの結果でE1側の設定を選び直しません。

## 評価と会計

各経路の初期・20更新ごと・最後を独立5,000件で決定論的/確率的に評価します。最初に両基準を満たした観測点、その後の観測点でも維持した最初の点、そこまでの実行ステップと標本失敗数を記録します。未評価更新での安全性を主張しません。点推定と各評価のWilson上限は分けます。

主学習・候補評価・切り替え判定・独立監査・実現可能性確認を分離します。経路の費用には既存prefixの費用を含めますが、共有prefix/suffixを新規実行として重複計上しません。試行費用と本比較費用も別です。モデル・勾配配列は`runs/`に保持し、報告には小さい集計だけを掲載します。

## 再現

CUDA対応Pythonと既存R0系列、T2 KL=.01のcheckpointが必要です。出力先は新しいパスを指定してください。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_safety_timing lab.tests.test_corridor_timing_protocol -v
python studies/reward_design/risky_corridor/safety_timing/run_experiment.py --mode prefixes --output runs/corridor-safety-timing/prefixes
python studies/reward_design/risky_corridor/safety_timing/run_experiment.py --mode train --pretraining 20 --budget 1000 --seeds 0 --output runs/corridor-safety-timing/paths/e1-pre20-n1000-seed0
python studies/reward_design/risky_corridor/safety_timing/verify_results.py --input runs/corridor-safety-timing/paths/e1-pre20-n1000-seed0
```

`--pretraining`、`--budget`、`--seeds`、`--kl`でS/Lと一致対照を実行します。`protocol.py`の`select_timing`、`select_budget`、`switches`、`curriculum_gate`が判定規則です。D4は`--kind curriculum --pretraining 0`、別動力学は`--mode feasibility`の後で`--dynamics bicycle --kind R0/P10/cold_bicycle/staged_bicycle`を使います。

`paths.json`には一意の経路記述子、`cohorts.json`には比較名との対応、`switches.json`と`scope.json`には判定を保存します。旧T2は`protocol.history(seed)`で参照できます。検証後に`analyze_results.py --input <全出力の親> --output <新規集計先>`で報告します。
