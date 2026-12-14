# PBRSの観測情報・補助Critic学習速度・信号制御

実行状況：観測・学習率・信号制御と除去対照の実験・集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

今回の具体的な3実験を、同じ疎なゴールタスク・Actor9次元・seed30〜34・160更新で比較します。主学習のHはPBRS、前進増分の除去対照ではS1です。目的/補助GAE=.95、補助target=.95を固定します。学習率だけでなく観測情報と明示的な信号制御を独立に比較します。

## 観測情報と補助学習率

V0=補助なし/位置なし、V1=L3=PBRS/位置なし、V2=補助なし/目的位置あり、V3=PBRS/両Critic位置あり、VG/VH=PBRS/目的または補助だけ位置ありです。位置は行動前のs/60、Criticのみ10→11次元に追加し、初期の追加重みを0にして初期関数とActor乱数を保持します。

L0〜L5は補助Criticの学習率倍率0、.1、.3、1、3、10です。Actorと目的Criticは3e−4、補助のみ別Optimizerです。重み2を全160更新で維持します。L0/L3の120更新までが旧P3/P1と一致することを確認しますが、旧160更新までの結果を補助維持の対照として流用しません。

## 維持・減衰・途中除去

PBRS/S1重み2のそれぞれについて、全160更新維持、120更新で0となる線形減衰、20/40/60/80/120更新後の除去を比較します。共通prefixを全状態保存後に分岐し、同じOptimizer・乱数・環境Generator状態から継続します。旧checkpointに不足する状態を推測せず、共通prefixの再実行は経験費用に計上します。

PBRS重み.5でも、維持・120更新後除去を全5seedで比較し、以前のseed34だけの事後選択を避けます。

明示的制御はrho=.5固定、およびRolloutごとに固定したrhoの線形減衰です。混合価値`−(1−rho)Phi+rho*Vhat`がGAEをrho倍にし、Actorでは実効重みalpha*rhoと同じになることをテストします。線形rhoと同じ実効重みの経路は別名を付けた共有経路で、独立した新規アルゴリズムとして数えません。

## 実験数・経験と診断

新規130経路は、75本の160更新の基準・線形・固定rho経路と、55本の共通checkpointからのsuffixです。新規更新数は17,000です。既存V0の5経路は再利用します。V1/L3など同一経路の別名は重複実行しません。実行した経験と、1条件の比較に必要なprefix込みの経験を分けます。

毎更新、補助値の−Phiに対する誤差、補助Advantage、目的/補助勾配、Adam実更新、成功・失敗数、初回成功までの経験、log stdを保存します。生勾配は時間和/エピソード平均で、PPO正規化後の更新と同一視しません。5,000件×決定論的/確率的評価を20更新ごとに行います。

`value_rmse`はNNと−Phiとの差です。これはPBRSでは真の補助価値に対する誤差ですが、前進増分S1の真の価値に対する誤差ではなく参照量です。補助なしV2はActorへの補助重みを0にし、使用しない補助NNの学習は目的NNと別OptimizerなのでActor・目的Criticへ干渉しません。

成績の集計・初回成功・信号の公開抜粋はresults、完全な毎更新ログ・勾配・モデル・Optimizer/RNG状態はrunsに置きます。成功を一度も経験しない条件も保持します。Critic誤差の時系列だけで、成功との因果媒介や適切な時期の自動消滅を証明しません。

補助lambdaの追加探索、報酬3成分の統合、他環境への適用は今回の実行範囲外です。

## 再現

CUDAが必要です。CPUへの自動切替や既存出力の上書きはしません。

```powershell
$env:PYTHONPATH = "lab/src;."
python -m unittest lab.tests.test_corridor_pbrs_control -v
python -m studies.reward_design.risky_corridor.pbrs_control.run_experiment --tag L3 --seed 30 --output runs/corridor-pbrs-control/example
python -m studies.reward_design.risky_corridor.pbrs_control.verify_results --input runs/corridor-pbrs-control/example
```

全経路は`specifications()`、固定設定は`config.toml`にあります。除去suffixには`--source`で同じseedの共通prefix経路を指定してください。
