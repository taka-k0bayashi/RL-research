# 技能獲得後に安全制約へ切り替えるE1実験

目的報酬だけで獲得した技能、またはP10の勾配射影で獲得した技能を、安全制約による最適化へ引き継ぎます。新しい報酬補正方式や技能依存の自動切替は導入しません。

実行状況：適用対象の実験・検証・集計を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 主比較

| ID | 最初の60更新 | 後半60更新 |
| --- | --- | --- |
| T0 | R0 | 目的報酬のみを継続 |
| T1 | R0 | Primal-Dual |
| T2 | R0 | 既存CPO型 |
| T3 | R0 | 既存の実Adam更新への制約付き射影 |
| T4 | P10 | P10を継続 |
| T5 | P10 | Primal-Dual |
| T6 | P10 | 既存CPO型 |
| T7 | P10 | 既存の実Adam更新への制約付き射影 |

全40経路、seed0〜4、E1外乱σ=.8、最終制約5%です。保存済みの60更新時点のActorとCriticを再利用します。モデル以外のOptimizer状態が保存されていないため、継続対照を含む全方式でActor/CriticのAdamを初期化します。Primal-Dualのλも0で開始します。

128並列環境と後半の乱数初期値をseedごとに揃えます。前半のシミュレータ状態・乱数・Optimizer状態を連続再開する実験ではありません。T4は失敗重み10、T3/T7の既存射影候補は重み20のままで、制約付き方式の数値処理は[前回の実装](../constrained_updates/README.md)から変更しません。

## 更新幅の対照

R0/P10の各初期方策から、目的報酬だけの信頼領域更新GR/GPを5seedずつ実施します。CPO型と同じ目的GAE・Fisher/CG・Critic更新を使い、失敗制約、回復処理、独立候補評価だけを外します。主比較40経路とこの10経路で計50経路です。

最初のKL上限は.001です。T2/T3/T6/T7のいずれかの方式が、全5seedで確率的評価の前進≥35、観測逸脱率≤5%を満たさない場合、4方式およびGR/GPについてKL=.003/.01を追加します。追加は60経路、最大合計110経路です。これは結果を見る前に定めた実行規則であり、統計的な安全保証ではありません。T0/T1/T4/T5にはKL上限を追加しません。

## 評価と費用

- 後半開始前と20/40/60更新後に、共通条件の独立5,000エピソードで決定論的・確率的評価を行います。
- 前後の固定車体速度1/2/3/4.5/6、両Actorモード、各1,000件で旋回技能を測ります。事前10方策のプローブは共有します。
- 有限速度集合での観測失敗率≤5%を満たす最大速度を記録し、該当なしを区別します。連続速度全域での安全保証ではありません。
- 過去の120更新R0/P10および冷開始A3/A4/A5を同じ評価乱数で測り直します。過去のR0/P10はOptimizer継続であり、今回の再初期化対照とは区別します。
- 主学習、候補評価、最終評価、技能プローブの経験と失敗を区別します。経路あたりの事前学習費用は含めますが、共有checkpointの費用を新規実行に重複計上しません。
- CPO型・実更新射影の候補評価には追加経験が必要です。同更新数の結果を同総経験数の優位性とは呼びません。

## 再現

CUDA対応Pythonと既存checkpointが必要です。CPUへの暗黙の切替はありません。出力先は新しいパスを指定してください。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_staged_safety -v
python studies/reward_design/risky_corridor/staged_safety/run_experiment.py --mode pilot --output runs/corridor-staged-safety/pilot
python studies/reward_design/risky_corridor/staged_safety/run_experiment.py --mode primary --output runs/corridor-staged-safety/primary
python studies/reward_design/risky_corridor/staged_safety/verify_results.py --input runs/corridor-staged-safety/primary
```

`verify_results.kl_gate(primary)`の規則が成立した場合だけ`--mode kl --output runs/corridor-staged-safety/kl`を実行します。全学習出力を`--mode probes --input <primary> [<kl>] --output <プローブ出力>`で評価し、`--mode historical`で履歴対照を測ります。

検証後、`scope.json`に`training_stages`（`primary`と実施した場合の`kl`）と`kl_decision`を保存し、`analyze_results.py --input <全出力の親> --output <新規集計先>`で報告を作ります。モデル・勾配のraw配列は`runs/`に保存し、研究報告には小さい集計を掲載します。新しい集計は既存研究を上書きしません。
