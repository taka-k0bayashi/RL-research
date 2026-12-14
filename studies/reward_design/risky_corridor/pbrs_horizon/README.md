# PBRSの補助GAEと自動除去

補助GAEの時間範囲と、固定時点を用いない除去を検証する独立した追加研究です。既存の環境・Actor・目的報酬は維持し、排除型報酬は追加しません。

実行状況：2実験の学習・集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 実験仕様

| 比較 | 条件 | seed | 更新 |
| --- | --- | --- | --- |
| K0〜K5-learned | 補助Actor λ=0/.5/.9/.95/.99/1、補助価値を学習 | 30〜34 | 160 |
| K0〜K5-zero | 同じλ、補助価値を0固定 | 30〜34 | 160 |
| D0〜D5 | 維持・固定40・成功率20%・80%・勾配比・両条件 | 新規40〜44 | 160 |

K3の2方式・10経路は既存の160更新維持条件を検証して再利用し、新規学習は80経路・12,800更新です。新規seedは判定閾値の選択に使用しません。目的GAEと補助Critic targetはλ=.95に固定し、補助Actorのλと分離します。全方式でActor9次元、Critic10次元、補助重み2、E1外乱σ=.8、ゴール60、128ステップです。

D2〜D5は10更新ごとに独立した512エピソードで評価し、D2/D3は成功率20%/80%以上で不可逆に補助を除去します。D4は勾配比2||gH||/(||gG||+1e−8)≤.5、D5は到達率20%以上かつ同じ比≤.5です。D4/D5は探索的比較です。D4も判定評価を実行して費用を共通化します。閾値は新規seedの結果を見る前に固定します。最大150更新まで判定し、除去は次の更新から作用します。

判定用の経験はActor/Critic学習に使わず、独立監査5,000エピソード×決定論的/確率的Actorとも乱数系列を分離します。主学習・判定・監査の経験数と標本失敗を区別し、固定40より効率的かを判定費用込みで比較します。勾配比は生の軌跡時間和・エピソード平均の勾配に基づき、実Adam更新とは同一視しません。

## 再現

CUDAが利用できるPythonで、リポジトリルートと`lab/src`を`PYTHONPATH`に設定します。CPUへ自動移行しません。

```sh
python -m unittest lab.tests.test_corridor_pbrs_horizon -v
python -m studies.reward_design.risky_corridor.pbrs_horizon.run_experiment --tag K0-learned --seed 30 --output runs/corridor-pbrs-horizon/paths/K0-learned-seed30
python -m studies.reward_design.risky_corridor.pbrs_horizon.run_experiment --tag D2 --seed 40 --output runs/corridor-pbrs-horizon/paths/D2-seed40
python -m studies.reward_design.risky_corridor.pbrs_horizon.verify_results --input runs/corridor-pbrs-horizon/paths/D2-seed40
python -m studies.reward_design.risky_corridor.pbrs_horizon.analyze_results --input runs/corridor-pbrs-horizon --output studies/reward_design/risky_corridor/pbrs_horizon/results
python -m studies.reward_design.risky_corridor.pbrs_horizon.verify_results --suite --input runs/corridor-pbrs-horizon
```

`run_experiment.specifications()`が新規80経路、`specifications(True)`が再利用込み90条件を返します。既存対照は`runs/corridor-pbrs-control/paths/L0-seed30`などの旧出力が必要です。新規経路は20更新ごとにモデル・全Optimizer・CPU/CUDA乱数・環境乱数・除去状態を保存します。生データは`runs/`、公開用の集計と図は本研究の`results/`に置きます。

報酬3成分の統合、別環境への適用、新しい残差関数の学習は今回の範囲外です。有限ホライズンの時間係数は解析値として示し、自動除去の成功や普遍的な優位性は結果を得る前に主張しません。
