# A2の復帰判定の分離

保存されたB2の軌跡だけから、速度のみ・姿勢のみ・両条件の判定を比較し、無外乱との差を差し引いた方式間差を計算します。旧研究の結果や判定閾値は変更しません。

```powershell
$env:PYTHONPATH='lab/src;.'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.recovery_criteria.analyze
```

追加学習・物理実行はなく、既存3,360軌跡のハッシュと元の両条件の判定の完全一致を確認します。出力先は上書きしません。分析結果はresults/RESULTS.mdへ保存します。
