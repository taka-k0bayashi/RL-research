# Studies

研究の目的、実験条件、結果、考察と再現用のデータを保存します。
リポジトリ全体のセットアップとCLIの使い方は[ルートREADME](../README.md)を参照してください。

| 分類 | 報告・用途 |
| --- | --- |
| 報酬設計 | [CarRacing：報酬設計と条件付き相対評価の研究報告](reward_design/car_racing/README.md)（2026-12-03、初期方策との追加比較を含む） |
| 報酬設計研究の整理 | [報酬・目的達成・技能の関係、成立条件と反例](reward_design/RESEARCH_SUMMARY.md) |
| 勾配の直接検証 | [Risky Progress：条件付き補正の作用と既存ログの再診断](reward_design/risky_progress/README.md) |
| 勾配干渉と学習経路 | [Risky Progress：結合方策の長期学習と勾配干渉](reward_design/risky_progress/exact_learning/README.md) |
| 学習規則と報酬の移行 | [Risky Progress：有限標本・共有MLP・制約化・補助減衰・多ステップの統合報告](reward_design/risky_progress/LEARNING_RESULTS.md) |
| 方策空間の最適化 | [Risky Progress：Natural GradientとFisher射影、パラメータ化の影響](reward_design/risky_progress/natural_gradient/README.md) |
| 期待値と分布の保護 | [Risky Progress v2：非線形の失敗確率と自由な速度分布での比較](reward_design/risky_progress/distribution_protection/README.md) |
| 安全性と最適性 | [Risky Progress：CPO型の制約付き最適化・回復更新との比較](reward_design/risky_progress/safety_comparison/README.md) |
| 行動選択と技能の分離 | [Risky Progress v3：実行時の安全性と基準分布による能力評価](reward_design/risky_progress/reference_skill/README.md) |
| 技能訓練の経験予算 | [Risky Progress v3：有限標本・総経験数を揃えた比較](reward_design/risky_progress/reference_skill/sampled/README.md) |
| 経験生成と技能目的 | [Risky Progress v3：2×2アブレーション、80条件](reward_design/risky_progress/experience_ablation/README.md) |
| 技能の再利用と費用 | [Risky Progress v3：目的変更と事前学習なしを含む総経験数](reward_design/risky_progress/skill_transfer/README.md) |
| 事前学習の長さ | [Risky Progress：途中checkpointと適応の総費用](reward_design/risky_progress/checkpoint_transfer/README.md) |
| 動力学での学習可能性 | [Risky Corridor：停止を許す加速度・旋回制御と合格条件](reward_design/risky_corridor/README.md) |
| 標準手法の再現 | [baselines](baselines/README.md) |
| 論文の再現 | [papers](papers/README.md) |

研究報告のデータと図は各研究ディレクトリに保存します。
大きなモデルやTensorBoardイベントはGit管理対象外の `runs/` に保存します。
