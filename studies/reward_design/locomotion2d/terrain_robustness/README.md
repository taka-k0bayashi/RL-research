# A2の地形難易度・仕事削減機構・時間窓回復

[実験計画](PROTOCOL.md)に従った追加学習なしの診断です。150条件の地形評価、50条件の関節再生、60条件の時間窓回復の集計・検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。元のJ群とH群の結果は変更していません。

生の評価軌跡、関節ごとのトルク・角速度、時間窓の中間結果は`runs/locomotion2d-robustness-mechanism/`へ保存します。NN推論はCUDA、物理と保存済み行動の再生はCPUです。

```powershell
$env:PYTHONPATH='lab/src;.'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
lab/.venv/Scripts/python.exe -m studies.reward_design.locomotion2d.terrain_robustness.run_study --raw runs/locomotion2d-robustness-mechanism/another-main --workers 4
```

既存の出力先がある場合は上書きせず停止します。結果を選ぶために評価を繰り返す実装ではありません。全条件の実行終了後に集計と検証を続けて実行します。進捗ファイルは書き出しますが、周期的に進捗を問い合わせる処理は含みません。
