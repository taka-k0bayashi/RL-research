# RL Research

強化学習アルゴリズムを、小さく再現可能な実験として検証するためのリポジトリです。

## セットアップとテスト

```powershell
uv sync --project lab
uv run --project lab python -m unittest discover -s lab/tests
```

CUDA対応GPUが利用可能な場合、学習は自動的にGPUを使用します。

## CartPole

4次元の状態を入力する方策をREINFORCEまたはActor-Criticで学習します。

```powershell
uv run --project lab train --config experiments/cartpole_reinforce.toml
uv run --project lab train --config experiments/cartpole_actor_critic.toml
uv run --project lab plot-results runs/<run-directory>
```

利用できるモデルは `linear`、`mlp_32`、`mlp_64x64`、
`transformer_d32_h4_ff64` です。Transformer名の `d32` は埋め込み次元、
`h4` はAttentionヘッド数、`ff64` はFeedforward層の幅を表します。

現在のREINFORCE設定はTransformerを3,000エピソード、Actor-Critic設定は
4モデルを30,000エピソード、それぞれ3つのseedで学習します。

モデルや学習率を一時的に上書きできます。

```powershell
uv run --project lab train --config experiments/cartpole_actor_critic.toml `
    --models transformer_d32_h4_ff64 --learning-rate 0.0003
```

学習曲線、確定した設定、モデル、評価結果、比較CSVとグラフは `runs/` に
保存されます。`Ctrl+C` を1回押すと、その時点の結果と
再開用チェックポイントを保存します。

```powershell
uv run --project lab train `
    --config experiments/cartpole_actor_critic.toml `
    --resume runs/<run-directory>/<model>/seed-<seed>/checkpoint.pt
```

## Pixel CartPole

4枚のグレースケール84×84フレームを入力するCNN方策を学習します。
`cnn_16x32_fc128` と `cnn_16x32_fc512x128` が利用でき、現在の実験設定は
`cnn_16x32_fc128` を使用します。

```powershell
uv run --project lab train --config experiments/cartpole_pixels_reinforce.toml
uv run --project lab train --config experiments/cartpole_pixels_actor_critic.toml
```

`episodes_per_update` 個の環境を並列実行し、1回のバッチ推論を共有します。

## 方策蒸留

学習済みのベクトル方策を教師として、Pixel CNNへ蒸留します。

```powershell
uv run --project lab distill-cartpole `
    --teacher runs/<run-directory>/mlp_32/seed-42/model.pt `
    --teacher-model mlp_32
```

同じ教師から状態入力のTransformerへ蒸留する場合：

```powershell
uv run --project lab distill-cartpole `
    --teacher runs/<run-directory>/mlp_32/seed-42/model.pt `
    --teacher-model mlp_32 `
    --student-model transformer_d32_h4_ff64 `
    --student-observation state
```

## Structure

```text
lab/src/rl_lab/
├─ algorithms/
│  ├─ reinforce.py                    # REINFORCE
│  ├─ actor_critic.py                 # Actor-Criticと評価
│  └─ distillation.py                 # 方策蒸留
├─ envs/
│  ├─ base.py                         # 環境アダプターのProtocol
│  ├─ cartpole.py                     # 状態入力CartPole
│  ├─ cartpole_pixels.py              # Pixel入力CartPole
│  ├─ point_maze.py                   # Point Maze (連続行動)
│  ├─ robots2d.py                     # A2 / G1 の矢状面モデル
│  └─ box2d_locomotion.py             # Box2D 2D歩行環境と報酬項
├─ models/
│  ├─ linear.py
│  ├─ mlp_32.py
│  ├─ mlp_64x64.py
│  ├─ transformer_d32_h4_ff64.py
│  ├─ cnn_16x32_fc128.py
│  └─ cnn_16x32_fc512x128.py
├─ train.py                           # 設定、実行、集計
├─ distill_cartpole.py                # 蒸留CLI
├─ locomotion_rollout.py              # 2D歩行の報酬内訳・GIF
└─ plot_results.py                    # 結果の可視化
```

## Point Maze

`gymnasium-robotics` の `PointMaze_UMaze-v3` を、ガウス方策のActor-Criticで学習します。
観測は位置・速度とゴール座標の6次元、行動は2次元の連続値です。報酬はスパースで、
ゴール到達でエピソードが終了するため、returnはそのまま成功率になります。

```powershell
uv run --project lab train --config experiments/point_maze_actor_critic.toml
```

## 2D歩行 (Unitree A2 / G1, Box2D)

報酬設計のたたき台用に、A2（四脚）とG1（ヒューマノイド）を矢状面（x前方・z上）
へ落とした軽量環境です。関節名・可動域・トルク上限・速度上限・リンク質量・重心・
ピッチ慣性はUnitree公式モデルの値を使っています。

| 環境 | 関節（Unitree名） | 観測 | 総質量 |
|---|---|---|---|
| `a2_2d` | `{FL,FR,RL,RR}_{thigh,calf}_joint` の8関節 | 30次元 | 40.07 kg |
| `g1_2d` | 両脚の `hip_pitch`・`knee`・`ankle_pitch`、`waist_pitch`、両腕の `shoulder_pitch`・`elbow` の11関節 | 41次元 | 35.11 kg |

- 出典: A2は `unitree_ros/robots/a2_description`、G1は `unitree_mujoco/unitree_robots/g1/g1_29dof.xml`。
- 面外の関節（hip roll/yaw、ankle roll、waist yaw/roll、shoulder roll/yaw、wrist）は0度に固定し、
  リンクは隣のピッチリンクへ合成しています。左右の脚は同じ平面上にあり、互いに衝突しません。
- 角度の符号はUnitreeと同じで、hip/thighのピッチが正なら足は後ろへ振れます。
- 制御はlegged_gymと同じです。行動は既定姿勢からの目標角オフセット（`0.25 rad`倍）で、
  PD制御を200 Hzで実行し、方策は50 Hzで動きます。
- 観測は胴体速度、ピッチ角速度、重力方向、速度指令、関節角・角速度、前回行動です。
  G1にはこれに歩容位相が加わります。
- 報酬項はlegged_gymの定義に合わせ、各項を制御周期（0.02 s）倍しています。
  このため重みはlegged_gymやunitree_rl_gymの設定とそのまま行き来できます。
  利用できる項は `tracking_lin_vel`、`lin_vel_z`、`ang_vel_pitch`、`orientation`、
  `base_height`、`torques`、`dof_vel`、`dof_acc`、`action_rate`、`dof_pos_limits`、
  `collision`、`feet_air_time`、`contact_no_vel`、`feet_swing_height`、`contact`、
  `alive`、`termination` です。

重みや速度指令はTOMLの `[environment_options]` で上書きできます。

```powershell
uv run --project lab train --config experiments/a2_2d_actor_critic.toml
uv run --project lab train --config experiments/g1_2d_actor_critic.toml
```

報酬の項目別内訳と実行速度を確認し、GIFを保存します。`--model` を省略すると
行動0（既定姿勢で立つ）で実行します。

```powershell
uv run --project lab locomotion-rollout --config experiments/g1_2d_actor_critic.toml `
    --model runs/<run-directory>/mlp_64x64/seed-42/model.pt --gif runs/g1.gif
```

Box2DのwheelはPython 3.12までしか配布されていないため、`lab/.python-version` で
3.12に固定しています。
