# A2の頑健性保護付き効率化L0〜L4

[実験計画](PROTOCOL.md)に従い、L0〜L4の50経路・各128更新と独立監査・集計・検証を完了しました。[研究結果](results/RESULTS.md)に保存しています。旧L案とは番号の意味を区別します。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.robust_efficiency.run_study --raw runs/locomotion2d-robust-efficiency/another-main --workers 8
```

生軌跡・checkpointはruns/、検証後の報告・CSVはresults/へ保存します。既存出力先は上書きしません。
