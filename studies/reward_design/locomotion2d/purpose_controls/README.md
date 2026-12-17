# A2の目的のみの追加学習対照

[計画](PROTOCOL.md)に従い、K0（平地）・K1（凹凸1cm）の20経路を追加し、既存J群との2地形×3報酬比較を完了しました。[研究結果](results/RESULTS.md)に評価・集計・検証の結果を保存しています。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.purpose_controls.run_study --raw runs/locomotion2d-purpose-controls/another-main --workers 4
```

方策・Critic・正規化・Adam・乱数を同じH0から引き継ぎます。生のcheckpoint・軌跡は`runs/`へ保存し、既存出力先は上書きしません。NNはCUDA、物理はCPUです。実行終了後は同じバッチで集計・検証まで進みます。

[実験B・Cの設計と費用案](NEXT_EXPERIMENTS.md)は実行済みの結果と区別しています。探索分散のcheckpoint解析は、決定論的/共通分散による物理評価の代わりにはなりません。
