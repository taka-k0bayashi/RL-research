# 失敗Criticのブートストラップ誤差と学習経路

「不正確なCriticによるブートストラップが、目的達成を阻害する自己強化的な停止過程に関与するか」を、勾配の推定誤差と固定targetの対照、外乱下での学習から検証します。数式の恒等式と、今回の停止を説明する主要因の特定は区別します。

実行状況：固定7方策の勾配診断、外乱下の実現可能性確認、70条件（新規50・再利用20）の比較と検証を完了しました。[研究結果](results/RESULTS.md)を参照してください。

- 固定方策：代表seed0の7時点。初期、2更新後、最初の失敗0件更新の直前／直後、C0/C1/C4の学習後。
- 参照勾配：16,384エピソードを独立4反復、baseline用は別の4,096エピソード。
- 推定器：128エピソード×独立256バッチでC0〜C5を比較。エピソード数による平均。clipping・正規化・Adam・Entropyなし。
- コースの分布：参照用の大きい環境群でも128件バッチの配分を繰り返し、環境数によるコース比率の違いを推定Biasに混ぜません。
- ActorλとCritic targetλ：(.95,1)の2×2、各5seed・120更新。対角C0/C1と、二つの交差条件を比較。
- E0/E1：R0、合成報酬PPO、C0、C1、C4、C5。Actor/CriticのOptimizer・勾配clipは共通。

E1は旋回速度にσ=.8rad/sの独立Gaussian外乱を加えます。報酬方式の結果とは独立に値を設定し、設計制御器が全5seedで前進35以上・逸脱率5%以下を満たすことを学習実行条件とします。遅延E2・曲率変更E3は今回の範囲に含めません。

独立した学習条件は70（新規50・既存E0の再利用20）です。2×2の対角10条件はE0と重複し、新規条件には数えません。既存方策・生データが必要なため、公開集計だけでは過去の再利用・介入評価を再現できません。設定は[config.toml](config.toml)。

CUDAが動くPython環境でリポジトリ直下から実行します。各出力先は新規ディレクトリにしてください。

```powershell
$env:PYTHONPATH = "lab/src;."
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/run_experiment.py --mode pilot --output runs/corridor-bootstrap-audit/pilot
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/run_experiment.py --mode gradients --output runs/corridor-bootstrap-audit/gradients
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/run_experiment.py --mode feasibility --output runs/corridor-bootstrap-audit/feasibility
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/run_experiment.py --mode train --output runs/corridor-bootstrap-audit/train
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/verify_results.py --input runs/corridor-bootstrap-audit/train
```

`verify_results.py`は各モードの出力を検証します。gradients・feasibility・trainそれぞれのJSON出力を`runs/corridor-bootstrap-audit/{mode}_verification.json`に保存してから、集計します。

```powershell
uv run --project lab python studies/reward_design/risky_corridor/bootstrap_audit/analyze_results.py --input runs/corridor-bootstrap-audit --output runs/corridor-bootstrap-audit/analysis
```

pilotの縮小データは本比較に混ぜません。WindowsでPyTorch DLLが制限される場合は、CUDA動作を確認したWSLで同じスクリプトを実行できます。CPUへの自動切り替えは行いません。全勾配・checkpointなどの大きいrawデータはruns/に保存し、Gitには小さい集計・図・報告書・入力hashを収録します。

参照勾配にも標本誤差があります。稀な失敗が参照に含まれない場合は、Biasが分かったとは結論しません。C4の失敗Criticは未学習、C5は安全性保証のない診断的介入として区別します。
