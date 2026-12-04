# Risky Progress：補助報酬の減衰と一段先のMeta-Gradient

実施日：2026-12-03。4方策×4補助方式の16条件、各5,000更新の期待勾配実験です。
**自動方式はP2/P3で重みをゼロにしましたが、P0/P1では残りました。全般的な自動消滅は未確立です。**

## 条件

補助報酬は `H=1−v(u−.5)^2/4` です。停止すれば1になり、Hの最適制御u=.5は
本来の最適制御u=1と異なります。環境のG/Fや行動集合は変更していません。

全方式に[能力依存の制約化L3](../adaptive_constraint/README.md)を共通に適用しました。
方策SGD学習率.1、初期λ=5、双対学習率.05、δ=.05です。
補助項だけを以下のように変え、初期α=2とします。

| 方式 | 補助項 |
| --- | --- |
| fixed | α=2、通常のH勾配 |
| linear | α=2(1−t/5000)、通常のH勾配 |
| conditional | α=2、同一速度に条件付けた真の相対H勾配 |
| automatic | α∈[0,2]を、一段先のGに対するMeta-Gradientで更新 |

automaticでは、現在のH勾配をh、共通の制約方向をdとして、
`theta_next=theta+.1*(d+alpha*h)`、
`dG(theta_next)/dalpha=.1*gradG(theta_next)・h` を正確に計算します。
`alpha_next=clip(alpha+10*dG/dalpha,0,2)` です。
meta学習率10と範囲[0,2]は本実験前に固定し、探索していません。
この微分は[有限差分テスト](../../../../lab/tests/test_risky_progress_learning.py)と一致しました。
outer目的はGだけで、安全性や長期の技能獲得は含みません。多段unrollのMeta-Gradientではありません。

## 結果

| 方策 | fixed 最終G | linear 最終G | conditional 最終G | automatic 最終G | automatic 最終α |
| --- | ---: | ---: | ---: | ---: | ---: |
| P0 | .9728 | .9744 | .9758 | .9734 | 1.5794 |
| P1 | .9461 | .9487 | .9520 | .9485 | .9245 |
| P2 | .8241 | .8353 | .8470 | .8732 | 0 |
| P3 | .5660 | .9060 | .5777 | .9776 | 0 |

![G・C・λ・α](figures/learning.png)

P0は全方式で成功基準に到達しました。P1ではconditionalのみ成功し、P2/P3は全方式で未達です。
P3のautomaticはGだけなら高い一方、C=.9776であり、安全な成功ではありません。
P2のautomaticも最終C=.0204ながらG=.8732に留まります。

自動方式のαが下がることと、主目的・安全性を両立することは別です。
今回、P0/P1ではαが残り、目的への短期影響だけでは完全な消滅を導けませんでした。
また、この設定では固定補助重みによる完全停止は再現していません。
重みの自動消滅や収束が一般に保証されたという結論にはしません。

## 再現

```powershell
uv run --project lab python studies/reward_design/risky_progress/adaptive_auxiliary/run_experiment.py --output runs/risky-auxiliary-repeat
uv run --project lab python studies/reward_design/risky_progress/adaptive_auxiliary/run_experiment.py --verify
```

CPU/NumPy・単一プロセス、約1.6秒です。
[曲線](../../../DATA.md)（外部データ：`data/learning.csv.gz`）、[全16条件](data/summary.csv)、[設定・入力SHA](data/run.json)、
[最終状態](../../../DATA.md)（外部データ：`data/final_state.npz`）、[manifest](manifest.json)を保存しています。
本スクリプトは共通の制約実装を呼び出し、補助項の扱いだけを切り替えます。

[統合報告](../LEARNING_RESULTS.md)
