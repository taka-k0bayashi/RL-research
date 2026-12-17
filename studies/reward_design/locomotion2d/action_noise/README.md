# A2の平均行動と探索分散

[計画](PROTOCOL.md)に従い、3cm地形で既存方策の決定論的Actor・共通ノイズの評価・集計・検証を完了しました。[研究結果](results/RESULTS.md)に保存しています。通常の確率的Actorの結果は再利用し、追加学習は行っていません。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.action_noise.run_study --raw runs/locomotion2d-action-noise/another-main --workers 4
```

既存出力先は上書きしません。生の軌跡はruns/、検証後の報告はresults/RESULTS.mdに保存します。
