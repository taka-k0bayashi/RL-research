# RL Research

強化学習アルゴリズムと報酬設計を、小さく再現可能な実験として検証するための
リポジトリです。Python / PyTorch / Gymnasiumを使用します。

このREADMEには構成と使い方を記載します。研究の目的・実験条件・結果・考察は
[研究ガイド](studies/README.md) を参照してください。初めて読む場合は、そこに記載した順番で全体報告と個別実験を辿れます。

## セットアップ

Python 3.11〜3.13とuvを使用します。MiniHackはLinux/macOSのみ対応しています。

```powershell
uv sync --project lab
uv run --project lab python -m unittest discover -s lab/tests
```

通常の `train` はCUDAが利用可能ならGPUを使います。状態入力CarRacingのPPOは
実験設定の `device` を使います（初期設定はCPU）。

## 構成

```text
experiments/               # 学習設定（TOML）
lab/
  src/rl_lab/
    algorithms/            # REINFORCE、Actor-Critic、PPO、蒸留
    envs/                  # Gymnasium環境と観測・報酬アダプター
    models/                # 方策モデル
    train.py               # 共通の学習CLI
    car_racing_research.py # 状態入力CarRacingの実験CLI
    distill_cartpole.py    # 蒸留CLI
    plot_results.py        # 共通学習結果の可視化
  tests/
studies/                   # 研究報告・保存データ・図の再生成スクリプト
runs/                      # ローカルの学習ログ・モデル（Git管理対象外）
```

## 共通の学習CLI

実験設定を選んで実行します。

| 環境 | 設定例 |
| --- | --- |
| CartPole（状態入力） | `experiments/cartpole_reinforce.toml`、`experiments/cartpole_actor_critic.toml` |
| CartPole（画像入力） | `experiments/cartpole_pixels_reinforce.toml`、`experiments/cartpole_pixels_actor_critic.toml` |
| CarRacing（画像入力） | `experiments/car_racing_actor_critic.toml` |
| Point Maze | `experiments/point_maze_actor_critic.toml` |
| MiniHack Room | `experiments/minihack_room_5x5_actor_critic.toml` |

```powershell
uv run --project lab train --config experiments/cartpole_actor_critic.toml
uv run --project lab plot-results runs/<run-directory>
```

モデルは `linear`、`mlp_32`、`mlp_64x64`、`transformer_d32_h4_ff64`、
画像入力用の `cnn_16x32_fc128`、`cnn_16x32_fc512x128` が利用できます。
モデルや学習率を上書きする例です。

```powershell
uv run --project lab train --config experiments/cartpole_actor_critic.toml `
    --models mlp_32 --learning-rate 0.0003
```

結果は `runs/<run-directory>/` に保存します。`Ctrl+C`で結果と再開用
チェックポイントを保存できます。

```powershell
uv run --project lab train --config experiments/cartpole_actor_critic.toml `
    --resume runs/<run-directory>/<model>/seed-<seed>/checkpoint.pt
```

## 状態入力CarRacingのPPO実験

共通CLIとは別に、報酬成分を分離して比較する専用CLIを使用します。
実験条件は `experiments/car_racing_research.toml`、手法と報酬の定義は
[研究報告](studies/reward_design/car_racing/ppo_reward_comparison/README.md) を参照してください。

```powershell
# 共通の速度帯を予備走行から作成
uv run --project lab python -m rl_lab.car_racing_research calibrate

# 設定ファイルに指定した手法とseedを順次学習
uv run --project lab python -m rl_lab.car_racing_research train

# 手法・seed・経験数を限定する場合
uv run --project lab python -m rl_lab.car_racing_research train `
    --methods B --seeds 0 --total-steps 1000000

# 完了済みの実験を再利用し、未完了の実験を続行
uv run --project lab python -m rl_lab.car_racing_research train --continue-suite `
    --output runs/<run-directory> --calibration runs/<run-directory>/calibration.json

# 単一のチェックポイントから再開
uv run --project lab python -m rl_lab.car_racing_research train `
    --checkpoint runs/<run-directory>/B/seed-0/checkpoint.pt `
    --output runs/<run-directory> --calibration runs/<run-directory>/calibration.json

# 保存した方策を描画して確認
uv run --project lab python -m rl_lab.car_racing_research evaluate `
    --checkpoint runs/<run-directory>/B/seed-0/checkpoint.pt --render

# 比較グラフを生成
uv run --project lab python -m rl_lab.car_racing_research plot --output runs/<run-directory>

# 学習ログをブラウザーで確認（通常 http://localhost:6006/）
uv run --project lab python -m tensorboard.main --logdir runs/<run-directory>

# 既存A/Bを再利用して報酬の対照実験E/Fを順次実行し、完了後に研究報告を生成
uv run --project lab python studies/reward_design/car_racing/reward_ablation/run_reward_ablation.py

# 操作方式・探索設定の比較、設定選択、軌跡単位の比較、研究報告の保存まで順次実行・再開
uv run --project lab python studies/reward_design/car_racing/run_remaining.py --device cuda

# CUDAへ変更した既存runをGPUで再開
uv run --project lab python studies/reward_design/car_racing/run_remaining.py --device cuda
```

確定した設定・校正データは実行ディレクトリ直下に、チェックポイント・エピソード別
CSV・評価CSV・TensorBoardログは `<method>/seed-<seed>/` に保存します。
各実験の完了時に `comparison.csv`、`comparison.json`、`comparison.png` を更新します。
チェックポイントは更新完了ごとに保存し、中断後は最後に完了した更新から再開します。

## CartPoleの方策蒸留

学習済みの状態入力方策を教師として、画像入力CNNまたは状態入力Transformerへ
蒸留できます。

```powershell
uv run --project lab distill-cartpole `
    --teacher runs/<run-directory>/mlp_32/seed-42/model.pt --teacher-model mlp_32

uv run --project lab distill-cartpole `
    --teacher runs/<run-directory>/mlp_32/seed-42/model.pt --teacher-model mlp_32 `
    --student-model transformer_d32_h4_ff64 --student-observation state
```

## 研究資料

詳細な数値配列・学習ログは外部アーカイブに分離しています。
保存済みの実験を再解析する場合は、[実験データの復元手順](studies/DATA.md)を参照してください。

- [研究ガイド・読む順番](studies/README.md)
- [CarRacing：報酬設計と条件付き相対評価の統合研究報告](studies/reward_design/car_racing/README.md)
- [標準手法の再現](studies/baselines/README.md)
- [論文の再現](studies/papers/README.md)

## 2D歩行（Box2D）

A2・G1の矢状面モデルを使った平地歩行環境です。関節目標角をPD制御し、速度追従や接触などの報酬内訳を記録できます。

```powershell
uv run --project lab train --config experiments/a2_2d_actor_critic.toml
uv run --project lab train --config experiments/g1_2d_actor_critic.toml
uv run --project lab locomotion-rollout --config experiments/a2_2d_actor_critic.toml
```

既定のPythonは3.12です。環境の動作テストと歩行学習の成立確認は別に扱います。
