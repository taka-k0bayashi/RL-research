# Studies

研究の目的、実験条件、結果、考察と再現用のデータを保存します。
リポジトリ全体のセットアップとCLIの使い方は[ルートREADME](../README.md)を参照してください。

| 分類 | 報告・用途 |
| --- | --- |
| 報酬設計 | [CarRacing：報酬設計と条件付き相対評価の研究報告](reward_design/car_racing/README.md)（2026-12-03、初期方策との追加比較を含む） |
| 勾配の直接検証 | [Risky Progress：条件付き補正の作用と既存ログの再診断](reward_design/risky_progress/README.md) |
| 標準手法の再現 | [baselines](baselines/README.md) |
| 論文の再現 | [papers](papers/README.md) |

研究報告のデータと図は各研究ディレクトリに保存します。
大きなモデルやTensorBoardイベントはGit管理対象外の `runs/` に保存します。
