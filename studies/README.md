# Studies

研究の目的、実験条件、結果、考察と再現用のデータを保存します。
リポジトリ全体のセットアップとCLIの使い方は[ルートREADME](../README.md)を参照してください。
重い実験データはGit履歴から分離しました。詳細結果の再解析には[外部アーカイブの復元](DATA.md)が必要です。

## 初めて読む方へ

この研究では、失敗を減らす学習が「行動を控えること」と「実行技能を改善すること」のどちらを促すかを調べています。次の順番で読むと、個別実験の経緯を知らなくても現在の結論を確認できます。

1. [研究全体の整理](reward_design/RESEARCH_SUMMARY.md)：研究目的、得られた証拠、成立条件と反例。
2. [CarRacingの統合報告](reward_design/car_racing/README.md)：補助報酬による停止と、探索・初期方策による解釈の限界。
3. [Risky Progressの案内](reward_design/risky_progress/README.md)：解析可能なモデルで勾配・最適化・技能獲得を切り分けた比較。
4. [Risky Corridorの事前検証](reward_design/risky_corridor/README.md)：動力学環境で確認できたことと、本比較を実施していない理由。

現在、条件付き補正を汎用的な解決策とする証拠は得られていません。解析モデルでは作用を確認しましたが、共有パラメータや多ステップで反例があります。Risky Corridorでは本比較の前提となる学習条件が未達です。

## 結果の確認と再現

| 目的 | 必要なものと確認範囲 |
| --- | --- |
| 結論と限界を読む | このリポジトリの報告・図・集計表で確認できます。 |
| 保存済み集計を読む | 各報告から小さなCSVや検証記録へ辿れます。元データからの独立した再計算とは区別してください。 |
| 保存済み結果を詳細に再解析する | 一部の生データ・途中方策は外部アーカイブが必要です。公開URLはありません。[データの利用条件と復元](DATA.md)を参照してください。 |
| 実験を新たに実行する | ルートREADMEのセットアップ後、各報告の設定・実行スクリプトを使います。計算費用が発生し、保存済み結果との数値的一致を保証するものではありません。 |

各報告の手法IDは、その実験内で定義しています。同じA/BやR0というIDでも、別の実験と同じ学習規則とは限りません。異なる環境や予算の表を一つの性能順位として比較しないでください。

## 個別研究一覧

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
| 減速方策の原因診断 | [Risky Corridor：操作介入・探索ノイズ・Critic時間観測×GAE](reward_design/risky_corridor/learning_diagnostics/README.md) |
| 標準手法の再現 | [baselines](baselines/README.md) |
| 論文の再現 | [papers](papers/README.md) |

研究報告のデータと図は各研究ディレクトリに保存します。
大きなモデルやTensorBoardイベントはGit管理対象外の `runs/` に保存します。

[学習可能な設定での失敗罰の再検証と条件付きの本比較](reward_design/risky_corridor/penalty_retest/README.md)を追加しました。

[Risky Corridorの報酬信号・信用割当・クリッピングの切り分け](reward_design/risky_corridor/signal_ablation/README.md)を追加しました。

[Risky Corridorの失敗Critic・GAE・軌跡baseline比較](reward_design/risky_corridor/failure_estimation/README.md)を追加しました。

[Risky Corridorのブートストラップ誤差・固定target・外乱下の比較](reward_design/risky_corridor/bootstrap_audit/README.md)を追加しました。

[E1の目的・失敗勾配と独立baseline選択](reward_design/risky_corridor/e1_baselines/README.md)を追加しました。

[E1の自動重み・制約付き更新と固定速度技能](reward_design/risky_corridor/constrained_updates/README.md)を追加しました。

[技能獲得後に安全制約へ切り替えるE1実験](reward_design/risky_corridor/staged_safety/README.md)を追加しました。

[安全制約の適用時期と経験費用](reward_design/risky_corridor/safety_timing/README.md)を追加しました。

[排除型報酬の独立確認と補助報酬の除去](reward_design/risky_corridor/auxiliary_rewards/README.md)を追加しました。

[疎なゴール報酬と補助報酬](reward_design/risky_corridor/sparse_shaping/README.md)を追加しました。

[PBRSの補助価値・GAEの機構比較](reward_design/risky_corridor/pbrs_mechanism/README.md)を追加しました。

[PBRSの観測・学習速度・信号制御](reward_design/risky_corridor/pbrs_control/README.md)を追加しました。

[補助GAEの時間範囲とPBRS自動除去](reward_design/risky_corridor/pbrs_horizon/README.md)を追加しました。

[目的・補助・排除型信号の統合](reward_design/risky_corridor/reward_integration/README.md)を追加しました。

[技能条件付き段階移行と安価な後半更新](reward_design/risky_corridor/skill_gated_updates/README.md)を追加しました。

[技能条件付き後半学習の安全余裕と通常PPO](reward_design/risky_corridor/safety_margin/README.md)を追加しました。

[A2平地歩行のPPO基準](reward_design/locomotion2d/flat_ground/README.md)を追加しました。

[A2の報酬内訳と早期終了](reward_design/locomotion2d/early_termination/README.md)を追加しました。

[A2のコスト分解と技能獲得後の効率化](reward_design/locomotion2d/efficiency_transfer/README.md)を追加しました。

- [A2の段階導入と性能保護付き効率化](reward_design/locomotion2d/performance_protection/results/RESULTS.md)

- [A2の性能余裕と更新棄却：新規seed確認](reward_design/locomotion2d/protection_ablation/results/RESULTS.md)
