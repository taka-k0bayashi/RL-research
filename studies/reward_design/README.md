# 報酬設計

報酬が誘発する行動と、学習信号の補正方法を比較します。

[研究全体の整理：報酬・目的達成・技能](RESEARCH_SUMMARY.md)では、成立条件・反例・費用の解釈と次の検証対象をまとめています。

- [CarRacing：報酬設計と条件付き相対評価の研究報告](car_racing/README.md)
- [Risky Progress：解析可能なモデルでの条件付き勾配診断](risky_progress/README.md)
- [Risky Progress：結合方策の長期学習と勾配干渉](risky_progress/exact_learning/README.md)
- [Risky Progress：反復学習・制約化・補助減衰・多ステップの統合報告](risky_progress/LEARNING_RESULTS.md)
- [Risky Progress：Natural GradientとFisher射影による方策空間での比較](risky_progress/natural_gradient/README.md)
- [Risky Progress v2：期待値の保護と分布の保護](risky_progress/distribution_protection/README.md)
- [Risky Progress：制約付き最適化と回復更新](risky_progress/safety_comparison/README.md)
- [Risky Progress v3：実行時の安全性と基準分布での技能](risky_progress/reference_skill/README.md)
- [Risky Progress v3：総経験数を揃えた有限標本の技能比較](risky_progress/reference_skill/sampled/README.md)
- [Risky Progress v3：経験分布と技能目的の2×2アブレーション](risky_progress/experience_ablation/README.md)
- [Risky Progress v3：技能の再利用と事前学習を含む総経験数](risky_progress/skill_transfer/README.md)
- [Risky Progress：途中checkpointによる学習長と総経験数の補足](risky_progress/checkpoint_transfer/README.md)
- [Risky Corridor：動力学環境と本比較の合格条件](risky_corridor/README.md)

- [Risky Corridor：減速方策の介入診断とCritic・GAE比較](risky_corridor/learning_diagnostics/README.md)

- [Risky Corridor：失敗罰の再検証と条件付きの本比較](risky_corridor/penalty_retest/README.md)

- [Risky Corridor：報酬信号・信用割当・クリッピングの切り分け](risky_corridor/signal_ablation/README.md)

- [Risky Corridor：失敗Critic・GAE・軌跡baselineと正規化](risky_corridor/failure_estimation/README.md)

- [Risky Corridor：ブートストラップ誤差・固定target・外乱下の比較](risky_corridor/bootstrap_audit/README.md)

- [Risky Corridor E1：目的・失敗勾配と独立baseline選択](risky_corridor/e1_baselines/README.md)

- [Risky Corridor E1：自動重み・制約付き更新と固定速度技能](risky_corridor/constrained_updates/README.md)

- [Risky Corridor E1：技能獲得後の安全制約](risky_corridor/staged_safety/README.md)

- [Risky Corridor：制約の適用時期・経験費用・切り替え判定](risky_corridor/safety_timing/README.md)

- [Risky Corridor：独立確認と補助報酬H0〜H3](risky_corridor/auxiliary_rewards/README.md)

- [Risky Corridor：疎なゴール報酬とPBRS](risky_corridor/sparse_shaping/README.md)

- [Risky Corridor：PBRSの補助価値とGAE](risky_corridor/pbrs_mechanism/README.md)

- [Risky Corridor：PBRSの観測・学習速度・信号制御](risky_corridor/pbrs_control/README.md)

- [Risky Corridor：補助GAEとPBRSの自動除去](risky_corridor/pbrs_horizon/README.md)

- [Risky Corridor：報酬3成分の統合](risky_corridor/reward_integration/README.md)

- [Risky Corridor：技能条件付き段階移行と後半更新](risky_corridor/skill_gated_updates/README.md)

- [Risky Corridor：安全余裕と技能条件付き通常PPO](risky_corridor/safety_margin/README.md)

- [A2平地歩行：通常PPOと目的報酬のみの成立性確認](locomotion2d/flat_ground/README.md)

- [A2：全報酬項・グループ・早期終了の診断](locomotion2d/early_termination/README.md)

- [A2：コスト個別成分と技能獲得後の効率化](locomotion2d/efficiency_transfer/README.md)

- [A2の段階導入と性能保護付き効率化](locomotion2d/performance_protection/results/RESULTS.md)

- [A2の性能余裕と更新棄却：新規seed確認](locomotion2d/protection_ablation/results/RESULTS.md)
