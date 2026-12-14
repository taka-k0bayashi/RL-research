# 技能条件付き段階移行と安価な後半更新

既存の統合実験を維持し、早すぎる補助除去・制約開始を延期する処理と、CPO型から安価な更新への置換を比較します。

実行状況：予備重み比較・独立確認・seed51診断・共通経験予算比較の学習と集計・最終検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

## 比較方式

| 方式 | 切り替え | 後半処理 |
| --- | --- | --- |
| J0 | 補助40・制約80更新後 | 既存I5と同じCPO型 |
| J1 | 同上 | Primal-Dual |
| J2 | 同上 | MC+LOO・固定重み |
| J3 | 同上 | 合成報酬Critic・GAE・通常PPO |
| J4 | 技能条件付き | CPO型 |
| J5 | 技能条件付き | Primal-Dual |
| J6 | 技能条件付き補助除去 | 目的学習のみ |
| J7 | 補助を維持 | 目的+PBRS、コストなし |

環境は既存のRisky Corridor E1、危険領域境界.7、許容進入率15%、ゴール60、128ステップのままです。Actor9次元・時間付きCritic10次元、目的/補助GAEと補助targetは.95、補助重み2です。CPO型はKL=.01、候補評価128本で共通化します。

技能条件は固定時点より早める規則ではありません。J4〜J6の補助除去は40更新以上かつ以前の学習batchに成功があることを要求します。J4/J5の制約開始は80更新以上・補助除去後40更新以上で、10更新ごとの独立512エピソードが到達率80%以上の場合だけです。条件未達なら補助または目的学習を続けます。J6は制約処理も独立判定も不要です。

Primal-Dualはβ=0で開始し、前のβをActorで使用後、`clip(beta + (batch_cost - .15), 0, 100)`で更新します。コストはMC+LOOで、候補評価は行いません。固定重みはMC・合成PPOそれぞれで1/5/10/20を先に比較します。J3は後半開始時に合成Criticを現在の目的Criticで初期化し、未学習の価値から始める差を避けます。Actor・目的/補助Optimizerは切り替えでリセットしません。

## 選択・独立確認・既知失敗を分ける

重みの予備比較は既存I1のseed50/52/53、80更新の全状態から各80更新、24suffixです。選択は両基準達成seed数、安全なゴール到達率、到達率、低コスト、小さい重みの順です。全予備条件を公開し、強すぎる重み20だけを対照にしません。

主比較は新規seed70〜74のJ0〜J7、40条件です。既知の失敗seed51は別の診断枠でJ1〜J7を新規実行し、J0は既存I5を再利用します。診断を独立確認の平均へ混ぜません。旧I5のseed50〜54も履歴対照として残しますが、診断51を重複する独立標本として数えません。

新規47本の全160更新と24本の80更新suffixで、実際の新規実行は71経路・9,440更新です。過去のprefixを再利用する予備比較では、新規suffix費用とprefix込みの1経路費用を分けます。

## 経験予算と検証

160更新と、主学習＋独立判定＋候補評価の合計200万実行ステップ上限を比較します。判定とその次の学習・候補評価を1更新単位として、予算内で完了した最後のActorを別に監査します。実消費の完全一致ではなく、未使用分と更新数も報告します。全Optimizer・CPU/CUDA/環境乱数・成功履歴・段階・βを20更新ごとに保存します。毎更新の実パラメータ変化から予算Actorも検証します。

```sh
python -m unittest lab.tests.test_corridor_skill_gated_updates -v
python -m studies.reward_design.risky_corridor.skill_gated_updates.run_experiment --method J5 --seed 70 --selection runs/corridor-skill-gated-updates/selection.json --output runs/corridor-skill-gated-updates/paths/J5-seed70
python -m studies.reward_design.risky_corridor.skill_gated_updates.verify_results --input runs/corridor-skill-gated-updates/paths/J5-seed70
python -m studies.reward_design.risky_corridor.skill_gated_updates.analyze_results --input runs/corridor-skill-gated-updates --output studies/reward_design/risky_corridor/skill_gated_updates/results
python -m studies.reward_design.risky_corridor.skill_gated_updates.verify_results --suite --input runs/corridor-skill-gated-updates
```

CUDA対応Pythonでリポジトリと`lab/src`を`PYTHONPATH`へ設定してください。CPUへ自動移行しません。`run_experiment.preliminary_specs()`が予備24条件、`specifications()`が新規47本、`specifications(True)`が再利用込み48条件です。予備条件は同モジュールの`train()`で既存I1のstep80と全Optimizer・乱数を復元し、結果を`preliminary/`へ保存します。`analyze_results.select_penalties()`の戻り値を`selection.json`へ保存してから主比較を実行します。予備の入力・出力と既存I5の生データも集計に必要です。

重いcheckpoint・毎更新の勾配は`runs/`、公開用の表・図・報告は本研究の`results/`です。技能条件による修復、制約充足、収束、新規性、他環境への一般化は実験前に保証しません。
