# Risky Progress：共有MLPの勾配干渉

実施日：2026-12-03。A〜Eを小規模な共有MLPで比較しました。
正確な勾配と有限標本N=128をそれぞれ5seed、各5,000更新、計50条件です。
**NVIDIA RTX A2000 / cuda:0で実行し、実際のCUDA割当・勾配更新・保存した重みの変化を確認しました。**

## 実験条件

状態のないbanditなので定数1を入力とし、Tanh16→Tanh16→線形2出力のMLPでa,bを生成します。
`pi_v∝exp(av)`, `pi_u∝p_base exp((b−3a)u)` とし、全層を学習します。
MLPの初期出力を固定オフセットで引いて、全条件の初期a=b=0を揃えました。
seedごとの初期重みは全手法で一致します。独立したMLPをGPU上でまとめて計算しており、
異なるseedや手法の間で重みを共有しているわけではありません。

SGD学習率.1、排除重み5、5,000更新です。標本版はGPU上で独立抽選し、
無条件LOOと同一速度内LOOを使用します。単独グループはゼロです。
NNの全学習パラメータ空間で各成分勾配を作り、D/Eの射影を行います。
a,bの2次元空間だけで射影した後に逆伝播する方式ではありません。
PPO、GAE、エントロピー、勾配クリップ、標準偏差正規化はありません。

## 結果

各行5seedの平均です。維持時刻は成功条件での中央値です。

| 勾配 | 手法 | 最終G | 最終C | 学習中G最小の平均 | C最大の平均 | 成功数 | 成功維持時刻 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正確 | A | .9981 | .9981 | .5000 | .9981 | 0/5 | — |
| 正確 | B | .9812 | .0201 | .2688 | .1374 | 5/5 | 1782 |
| 正確 | C | .9832 | .0201 | .3240 | .1374 | 5/5 | 1517 |
| 正確 | D | .9982 | .0205 | .5000 | .2644 | 5/5 | 177 |
| 正確 | E | .9982 | .0205 | .5000 | .2644 | 5/5 | 177 |
| 標本 | A | .9981 | .9981 | .5000 | .9981 | 0/5 | — |
| 標本 | B | .9803 | .0199 | .2539 | .1374 | 5/5 | 1917 |
| 標本 | C | .9832 | .0201 | .3060 | .1381 | 5/5 | 1673 |
| 標本 | D | .9975 | .0203 | .5000 | .2925 | 5/5 | 267 |
| 標本 | E | .9974 | .0204 | .5000 | .2809 | 5/5 | 262 |

![5seedの中央値と最小〜最大](figures/learning.png)

共有NNでも、Cだけでは前進の一時的な抑制を防げず、D/Eはそれを抑えました。
ただしB/Cも最終的には全seedで成功しており、最終性能だけでは途中の問題を判定できません。
D/Eでも途中の安全性は保証されません。今回もEの明確な優位性は示していません。
定数入力の小さなMLPでの結果であり、観測依存の連続制御NNの技能獲得を実証したものではありません。

## 再現・保存

```powershell
uv run --project lab python studies/reward_design/risky_progress/shared_network/run_experiment.py --output runs/risky-network-repeat
uv run --project lab python studies/reward_design/risky_progress/shared_network/run_experiment.py --verify
```

実行時間約87秒、50ネットワークをバッチ計算しました。CUDAが利用できなければ停止します。
[run.json](data/run.json)に実GPU・割当量・設定・時間・入力SHA・最終checkpointパスとSHAがあります。
重み・SGD状態・各seedのGPU RNG状態は `runs/risky-network-shared_network/` に1,000更新ごとに保存しました。
重みはGit対象外です。[曲線](../../../DATA.md)（外部データ：`data/learning.csv.gz`）、[全結果](data/summary.csv)、
[集計](data/aggregate.csv)と[manifest](manifest.json)を保存しました。
重みも検査する`--verify`には、run.jsonに記録したローカルcheckpointが必要です。
モデル・射影・実GPU更新の[テスト](../../../../lab/tests/test_risky_progress_network.py)も実施しています。

[統合報告](../LEARNING_RESULTS.md)
