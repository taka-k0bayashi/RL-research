# A2の水平外乱からの回復

[計画](PROTOCOL.md)に従い、H0・K0・K1・J0〜J3の前後方向の外乱耐性の評価・集計・検証を完了しました。[研究結果](results/RESULTS.md)に保存しています。追加学習は行っていません。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.push_recovery.run_study --raw runs/locomotion2d-push-recovery/another-main --workers 4
```

既存出力先は上書きしません。生軌跡はruns/、検証後の研究結果はresults/RESULTS.mdへ保存します。
