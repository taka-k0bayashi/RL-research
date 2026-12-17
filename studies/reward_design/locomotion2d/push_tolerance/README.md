# A2の外乱強度と固定時刻に対する非転倒率

[計画](PROTOCOL.md)に従い、7方式・10seedで外乱許容範囲の評価・集計・検証を完了しました。[研究結果](results/RESULTS.md)に保存しています。追加学習は行っていません。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.push_tolerance.run_study --raw runs/locomotion2d-push-tolerance/another-main --workers 4
```

生軌跡はruns/へ保存し、既存出力先は上書きしません。検証済みの結果はresults/RESULTS.mdへ保存します。[次のL0〜L4学習設計](ROBUST_EFFICIENCY_PLAN.md)は未実装・未検証です。
