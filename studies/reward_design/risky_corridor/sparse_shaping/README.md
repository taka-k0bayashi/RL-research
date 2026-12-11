# 疎なゴール報酬と補助報酬の成立条件

実行状況：適用対象の実験・集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

前進距離の最大化から、128ステップ以内にコース上で進行位置60へ到達する確率の最大化へ目的を変更する別タスクです。E1の物理・コース・外乱sigma=.8・停止の許容は維持します。成功+1は一度だけ、途中の目的報酬は0、逸脱・成功・時間切れで終了します。同時の到達と逸脱は逸脱を優先します。明示的な失敗罰はありません。

## 比較

| ID | 補助報酬 | 重み |
| --- | --- | --- |
| S0 | なし | 0 |
| S1 | 前進増分/60 | 0.5、2 |
| S2 | Phi(next)−Phi(now)、Phi=clip(s/60,0,1) | 0.5、2 |
| S3 | 負の中央偏差 −(d/w)²/128 | 0.5 |

新規seed30〜34、計30経路です。全方式で120更新の後に補助を除去して40更新だけ目的報酬で継続します。追加40更新の費用・性能は120更新時点と分離し、Optimizerを初期化しません。gamma=1、目的/補助GAE=.95、128並列、MLP64×64、学習率3e−4、合成AdvantageへのPPOclip=.2、Entropy=.001を固定します。

S2はゴール・逸脱・時間切れを含むすべての終端でPhi=0とし、終了後の補助を0にします。各エピソードのPBRS合計が0となることを実際の収集と評価で確認します。S1とPBRSを同じ目的関数の手法とは扱いません。

成分別Criticの構成を前回と共通化します。重み0では補助CriticをActor信号から除きます。Actorの既存9次元観測、Criticの残り時間を含む10次元観測を維持します。絶対進行位置は観測に含まれないため、ゴールタスクの完全なMarkov状態をNNが観測しているという仮定は置きません。潜在状態のPhiによる望ましい累積報酬の性質と、近似Criticを使うPPOの挙動は区別します。

## 実行条件と評価

まず設計制御器を速度4.5/5/6、各5seed×5,000件で評価し、同じ速度が全seedで到達率80%以上になることを確認します。不成立なら学習を開始せず否定的結果を残します。学習後にS0が成功しない場合も条件を除外しません。

初期・20更新ごと・120/160更新で、独立した5,000エピソードを決定論的/確率的に評価します。主指標は到達率、0〜120更新の正規化AUC、最初に80%へ到達した観測点までの主学習経験、その後の観測点での維持、除去後の到達率です。CriticのMC-returnに対するRMSE、Advantage分散、成功・失敗数、実行ステップ数、PBRS相殺残差も保存します。MC-returnの誤差はサンプル誤差を含み、真の値関数に対する誤差とは同一ではありません。

最適方策を保存することは学習高速化を保証しません。正確なVprime=V−alphaPhiでAdvantageが一致する数値対照を含めます。[PBRSの原典](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)を参照してください。合成Critic比較・自動重み・H4/H5は今回の実行範囲外です。

## 再現

CUDAが必要です。CPUへ自動切替しません。重いモデル・差分・エピソード配列は既存のruns、小さい研究集計は本ディレクトリのresultsに保存します。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_sparse_shaping -v
python -m studies.reward_design.risky_corridor.sparse_shaping.run_experiment --mode feasibility --output runs/corridor-sparse-shaping/feasibility
python -m studies.reward_design.risky_corridor.sparse_shaping.run_experiment --method S2 --weight 0.5 --seed 30 --output runs/corridor-sparse-shaping/example
python -m studies.reward_design.risky_corridor.sparse_shaping.verify_results --input runs/corridor-sparse-shaping/example
```

全条件は`run_experiment.specifications()`、固定設定は`config.toml`にあります。出力先が既存なら上書きせずエラーにします。
