# A2の保護による学習停滞の監査

L群の保存された採否履歴とcheckpointから、実際に保持された更新と初期状態の一致を検証します。追加学習・物理実行・NN推論はありません。

```powershell
$env:PYTHONPATH='lab/src;.'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.protection_bottleneck.analyze
```

旧結果は変更せず、results/へ出力します。[M群の実行前設計](M_COMPARISON.md)に基づく比較は、[protected_directions](../protected_directions/results/RESULTS.md)で実装・実行・検証を完了しました。
