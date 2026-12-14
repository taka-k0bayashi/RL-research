# 目的・補助・排除型信号の統合

疎なゴール報酬、前進PBRS、ゴールと両立し得る危険領域コストを統合する研究です。

実行状況：事前評価・本学習・同経験予算比較・集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 環境と事前条件

E1の物理、外乱σ=.8、128ステップ、ゴール60、Actor9次元を維持します。目的Gはゴール到達時+1、補助Hは終端ポテンシャル0を用いたPBRSです。コストCは有効な遷移後の状態で`|d|/w > b`となったことが1回以上あるエピソードの指標です。危険領域では終了せず、従来どおり逸脱時とゴール時に終了します。Cとゴール到達は同時に成立できます。

初期候補b=.8・許容率5%は既定の設計制御器で成立しませんでした。制御器のゲインを校正し、b=.7・許容率15%を採用しました。設計制御器は全校正seedで到達率95.12%以上・危険進入率11.88%以下、コストなしの既存方策は平均到達率97.07%・危険進入率20.20%でした。境界と許容率は新規seed50〜54の学習結果では選択しません。旧来の逸脱率5%とは異なるコストです。

## 比較

| ID | 1〜40 | 41〜80 | 81〜160 |
| --- | --- | --- | --- |
| I0 | 目的PPO | 同左 | 同左 |
| I1 | 目的+PBRS | 目的PPO | 目的PPO |
| I2 | 合成報酬PPO、PBRSあり | 固定ペナルティPPO、PBRSなし | 同左 |
| I3 | 目的CPO型 | 同左 | 同左 |
| I4 | 目的+PBRSのCPO型 | 目的CPO型 | 同左 |
| I5 | 目的+PBRS | 目的PPO | 目的CPO型 |

新規seed50〜54、30条件×160更新です。目的GAE・補助GAE・補助targetは.95、PBRS重み2、I2の固定コスト重み20です。I3〜I5は同じCPO型、KL上限.01、同じ候補評価予算です。候補評価は別枠の128/256エピソード試行で技術的条件を確認して固定します。コストAdvantageはMC+LOOで、コストCriticをActorに使用しません。

I2は合成報酬の単一GAEと単一クリッピングを使用し、合成CriticだけがActorの信号を作ります。診断用の目的/補助Criticは独立して学習します。CPO型は既存実装と同じくCriticを全batchで1回更新し、ActorのEntropyとPPOクリッピングを使用しません。この違いも比較の限界として報告します。

## 経験予算

同じ160更新の比較に加え、主学習と候補評価を合計200万実行ステップに制限した比較を行います。上限内で完了した最後の更新のActorを独立に評価します。更新単位のため実消費を完全一致させるものではなく、未使用分と更新数を報告します。共通監査は別項目で会計し、すべての経験を合計した値も公開します。

危険領域に入ったエピソード数、再進入を含む進入回数、逸脱数を区別します。初めて到達率80%以上かつ制約以下になった時点と、その後の観測点で維持できた時点までの経験を記録し、未達seedを除外しません。候補評価や固定方策の区間推定から、学習全体の安全性保証は主張しません。

## 再現

CUDAが利用できるPythonを使い、リポジトリルートと`lab/src`を`PYTHONPATH`に設定します。

```sh
python -m unittest lab.tests.test_corridor_reward_integration_environment lab.tests.test_corridor_reward_integration -v
python -m studies.reward_design.risky_corridor.reward_integration.run_experiment --method I5 --seed 50 --output runs/corridor-reward-integration/paths/I5-seed50
python -m studies.reward_design.risky_corridor.reward_integration.verify_results --input runs/corridor-reward-integration/paths/I5-seed50
python -m studies.reward_design.risky_corridor.reward_integration.analyze_results --input runs/corridor-reward-integration --output studies/reward_design/risky_corridor/reward_integration/results
python -m studies.reward_design.risky_corridor.reward_integration.verify_results --suite --input runs/corridor-reward-integration
```

`run_experiment.specifications()`に30条件を列挙しています。集計には生の学習出力と事前評価・候補試行の入力（`feasibility.csv`、`feasibility_initial.csv`、`selection.json`、`pilot_summary.json`）が必要です。重いモデル、Optimizer状態、毎更新の勾配・実更新は`runs/`に保存し、公開用の表・図・報告だけを本研究の`results/`に置きます。CPUへ自動移行しません。
