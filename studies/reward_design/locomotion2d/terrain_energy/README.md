# J群：効率化コスト×浅い凹凸地形の比較

共通方策10seedからのJ0〜J3各128更新と、起点を含む平地・凹凸100監査を完了しました。[本比較の結果](results/RESULTS.md)と[計画](PROTOCOL.md)を参照してください。下記の動作試行記録は本比較と区別します。

| 方式 | 効率化コスト | 地形 |
| --- | --- | --- |
| J0 | 既存A3（トルク・関節加速度・行動変化） | 元の平地 |
| J1 | 絶対機械仕事 | 元の平地 |
| J2 | 既存A3 | 浅い凹凸 |
| J3 | 絶対機械仕事 | 浅い凹凸 |

通常の速度追従目的は共通です。交互接地や滞空時間を直接指定する項は追加しません。元のBox2D実装・報酬定義は変更せず、この研究ディレクトリの派生環境だけで処理します。

## 地形

平地では元の単一edgeを維持し、既存の保存済み行動で物理再生が一致することを検査します。凹凸では実際の衝突地形を開いたchainに置き換えます。地面の基準・摩擦は元と共通で、x=0.8mまでは平地、0.5mかけて起伏を増やします。振幅上限1cm、波長0.5/0.79mの混合を0.1m間隔の頂点で表現します。関節・脚の寸法に対して小さな起伏を与え、初期接触を変えずに地形の影響を調べるための予備設計値で、有効性が確認された難易度ではありません。

位相はreset seedから決定し、報酬条件によらず同じseedなら同じ地形になります。衝突形状・頂点・高さ・ハッシュを実物で検査します。rough環境の描画も実際の地形頂点を用います。剛体モデルと観測は同じであり、3D、段差、未知地形を先読みするセンサーを加えた実験ではありません。

## 報酬の単位と校正

A3の係数は0.3です。絶対機械仕事は既存のsubstep計測と同じモータトルクと関節速度からJ単位で計算します。J1/J3で用いる係数は **0.0007924458068710644 reward/J** です。

この値は既存H0最終方策・10seed・各128episodeの監査データで、`0.3×A3総量 / 絶対機械仕事総量`として計算しました。共通起点分布で平均的な罰の大きさを合わせるための一つの共通係数であり、学習結果を見て選んだ重みではありません。学習中や凹凸上でも罰が等しくなることは保証しません。絶対機械仕事は電力消費・符号付き仕事・衝突損失の総和とは異なります。

校正の元データとハッシュは[calibration.json](calibration.json)に記録します。使った既存経験を新規に収集したようには数えません。生存報酬や終了罰による補正は加えないため、特に冷開始では早期終了や停止が再発し得ます。今回の短い試行は、その問題が解決されたことを示しません。

## 学習の引継ぎ

温開始は同じseedのH0最終checkpointから方策・Critic・正規化・Adam・Torch乱数を引き継ぎ、全方式で環境を同じ規則でfresh resetします。Box2Dの厳密な再開ではありません。冷開始は新しいネットワーク・Optimizer・正規化で開始します。各地形の初期観測で正規化を初期化するため、平地の観測を二重に加えるCollectorは使いません。

入口の温開始128更新という既定値は、既存の後半効率化研究と同じ主学習量を比較できるようにするための候補値です。凹凸上で十分であることは未確認で、冷開始との本比較で採用する学習予算・全経験費用の扱いは別途固定する必要があります。

## 動作試行の範囲

seed100の4方式×温開始/冷開始を、各4更新・4,096stepだけ実行します。実際のCUDA割当と非ゼロのActor更新、温開始の状態一致、平地の物理再生、凹凸の衝突形状、checkpointの安全な読込を検証します。これらは開発検証であり、8方式の学習性能比較や歩容創発の証拠ではありません。

```powershell
$env:PYTHONPATH='lab/src;.'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.terrain_energy.run_experiment --method J0 --seed 100 --trial --calibration studies/reward_design/locomotion2d/terrain_energy/calibration.json --output runs/locomotion2d-terrain-energy/another-trial
```

既存の出力先を上書きせず停止します。生のcheckpointと計測データは `runs/` に保存します。本比較では`audit.py`の実地形に対応した独立評価と歩容計測を使用します。元の平地専用評価器を凹凸評価にそのまま流用しません。

## 本比較の再実行

```powershell
$env:PYTHONPATH='lab/src;.'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.terrain_energy.run_suite --output runs/locomotion2d-terrain-energy/another-main --workers 4
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.terrain_energy.analyze_main --raw runs/locomotion2d-terrain-energy/another-main --output runs/locomotion2d-terrain-energy/another-analysis
```

既定値は温開始40経路と100監査です。冷開始の本比較を含みません。`run_suite`は全経路と監査の整合・入力checkpoint・実際のCUDA更新・生のtraceのハッシュを検査してから完了記録を作成します。`verify_main`ではさらに実際の初期状態の引継ぎ、評価用seed・地形の対応、traceからの評価再計算と集計の整合を検査します。
