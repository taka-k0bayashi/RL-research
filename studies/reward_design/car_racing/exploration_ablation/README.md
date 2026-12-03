# 操作方式・探索設定と走行の学習可能性

状態観測、固定コース42、最大512ステップ、停止許容という環境は報酬項の切り分けと共通です。
目的報酬Gだけを使用し、各5seed（0〜4）、100万ステップで以下を比較します。

| ID | 方策の独立操作 | Entropy係数 |
| --- | --- | ---: |
| A | steer / gas / brake | 0 |
| A1 | steer / throttle | 0 |
| A2 | steer / gas / brake | 0.01 |
| A3 | steer / throttle | 0.01 |

Aは報酬項の切り分けの実験を再利用し、A1〜A3は同じ初期化規則のPPOで新しく学習します。
MLP 64×64、Tanh、学習率3e-4、clip 0.2、γ=1、GAE λ=0.95、32並列環境、
10 epoch、minibatch 256を維持します。2次元化ではActorの出力数だけが変わります。

## 操作とEntropy

2次元方策のtanh出力を `(steer, throttle)` とし、
`gas=max(0,throttle)`、`brake=max(0,-throttle)` に変換します。
アクセルとブレーキの同時操作を避けますが、停止は引き続き可能です。
初期平均のthrottleはほぼ0であり、3操作のgas/brakeが約0.5になる初期条件とは異なります。
したがって、差が出ても操作次元だけの効果とは断定しません。

Entropyは潜在Gaussianだけでなく、tanh後の独立操作座標で定義します。
`H(Normal) + E[log|J_tanh|] + log_scale` を再パラメータ化した1サンプルで推定し、
PPOのminibatch平均lossから `0.01 × entropy` を引きます。
3操作のlog_scaleは `-2 log 2`、2操作は0です。
2次元の場合のentropyはsteer/throttle上のもので、3次元gas/brake空間の密度ではありません。
診断には潜在std、実操作std、実操作entropy、KL、勾配、clip率を別々に保存します。

## 相対評価の比較に用いる設定の選択規則

各seedで、最終評価の前進距離20以上かつ停止率20%以下を走行基準とします。
基準を満たすseed数、最小前進距離、平均前進距離を降順に比較し、
さらに平均停止率、手法名の昇順で同点を解消します。個別の良いseedだけは選びません。

全5seedが基準を満たしたかを記録します。ただし基準を満たすだけでは学習による技能改善を示しません。
未学習方策との追加比較は [結果](RESULTS.md) を参照してください。
その場合も選択規則で得た設定の軌跡単位の相対評価比較を実行しますが、探索的比較と明示します。
この選択は固定コース・5seedに適合する可能性があり、汎化性能の評価ではありません。

## 再現と保存データ

探索設定の比較、共通設定の選択、速度帯の固定、相対評価の比較をまとめて実行するスクリプトです。
リポジトリルートから使用します。既存runでは完了済みジョブを再学習せず、記録された条件を確認します。

```powershell
uv run --project lab python studies/reward_design/car_racing/run_remaining.py --device cuda
```

保存済みの [設定](data/configs.json)、[校正値](data/calibration.json)、[実行記録](data/provenance.json) が
各比較の条件と出所です。チェックポイントはGit管理外のrunに保存しています。
結果の根拠は [集計結果](RESULTS.md)、CSV・図・SHA256 manifestを照合してください。

相対評価のcombined条件では計算デバイスを途中で変更しました。
探索設定の比較とは分けて、[相対評価比較のデバイス条件](../trajectory_comparison/README.md#今回の計算デバイスの変更)に記録しています。
