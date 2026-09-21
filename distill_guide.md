# Go2 Jump：教师策略到深度学生策略的蒸馏与 DAgger 手册

本文面向 `go2_jump_distill`。目标是把使用特权高度观测的 Jump 教师，蒸馏为使用前向深度图的学生策略，并用 DAgger 解决学生实际运行时的跑偏与越障失败。

## 1. 已知模型、目录与基本概念

教师策略：

```text
/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/jump_go2/Jul09_11-35-21_Skills_jump_pEnergySubsteps7.e-6_rTrackVel5.e+0_pTorqueExceed1.e+0_pPosY8.e-1_pTorques4.e-5_pHipPos5.e+0_pDorErr1.5e-1_noPenCurriculum_noCurriculum_noPush_allowNegativeReward_fromJun04_14-19-57/model_22000.pt
```

下文以环境变量表示该路径，避免重复书写：

```bash
export JUMP_TEACHER=/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/jump_go2/Jul09_11-35-21_Skills_jump_pEnergySubsteps7.e-6_rTrackVel5.e+0_pTorqueExceed1.e+0_pPosY8.e-1_pTorques4.e-5_pHipPos5.e+0_pDorErr1.5e-1_noPenCurriculum_noCurriculum_noPush_allowNegativeReward_fromJun04_14-19-57/model_22000.pt
```

请注意：上面变量中的文件名必须与实际教师路径完全一致。若复制时遗漏了名称片段，请直接使用本节给出的完整绝对路径。

角色分工：

| 角色 | 输入 | 动作作用 |
| --- | --- | --- |
| 教师 | 特权高度观测等完整状态 | 生成高质量动作标签 |
| 学生 | 本体观测 + 前向深度图 | 部署时实际控制机器人 |
| DAgger 教师 | 学生实际到达的状态 | 只生成“此时应如何纠偏”的标签 |

`jump.height=[0.05, 0.50]` 是**地形生成配置范围**，不是学生已经验证可通过的范围。学生的真实能力必须用固定高度、多回合评估测量。

## 2. 第零步：验证教师策略

先以单个 Jump 评估教师。不要使用多 Jump 赛道来判断该单 Jump 教师，否则累计台阶高度可能与通用落地判据冲突。

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_jump_distill \
  --checkpoint_path "$JUMP_TEACHER" \
  --num_envs 32 --num_gaps 1 --episodes 100 --episode_length 10 \
  --command_velocity 1.65 --seed 9301 \
  --nominal --headless --no_plots
```

作用：确认教师与当前任务配置、Isaac Gym 环境以及成功判据匹配。只有教师可用，后续蒸馏标签才可信。

对于本任务，`success_pos_x=3.4 m`；评估器还要求越障后连续稳定若干步、姿态正常、机身高度在允许范围并有足端接触。它不是“只要前脚跨过障碍就成功”。

## 3. 第一阶段：收集教师示范数据

使用 `1_collect.py` 收集教师轨迹。这个脚本是纯教师采集器，不是 DAgger 采集器。

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_jump_distill \
  --checkpoint_path "$JUMP_TEACHER" \
  --output_dir legged_gym/logs/go2_jump_distill_trajs \
  --num_envs 128 \
  --target_trajectories 2000 \
  --episode_length 10 \
  --include_failures \
  --seed 9201 \
  --headless
```

作用：收集正常接近、起跳、越障和落地时的深度图、本体观测及教师动作标签，作为学生的基本行为数据。

检查点：等待输出 `[COLLECT] COMPLETE`。若使用了 `--include_failures`，`target_trajectories` 表示保留的完整轨迹总数，不再只表示成功轨迹数。

## 4. 第二阶段：离线基础蒸馏（冻结控制骨干）

第一轮不要立即训练全部网络。先从教师权重初始化学生，冻结动作 MLP、GRU、速度估计器等控制骨干，仅训练深度 CNN，让视觉特征尽可能对齐教师高度特征。

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_jump_distill --headless \
  --checkpoint_path "$JUMP_TEACHER" \
  --disable_ckpt_manipulator \
  --offline_dataset_only \
  --num_envs 32 \
  --dataset_dir legged_gym/logs/go2_jump_distill_trajs \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --freeze_teacher_backbone \
  --learning_rate 1e-4 \
  --max_iterations 2000 \
  --save_interval 200 \
  --run_name Jump_BC_frozen_teacher_backbone
```

作用：得到干净的基础学生。例如从教师 `model_22000.pt` 开始训练 2000 轮后，典型输出为 `model_24000.pt`。

该模型不是教师：它是深度学生模型，只是大部分控制参数仍保持教师初始化值。它常是后续 DAgger 的良好起点。

## 5. 第三阶段：诊断基础学生

### 5.1 无 oracle 的真实学生评估

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_jump_distill \
  --checkpoint_path legged_gym/logs/distill_jump_go2/<基础学生运行目录>/model_24000.pt \
  --num_envs 32 --num_gaps 1 --episodes 100 --episode_length 10 \
  --command_velocity 1.65 --seed 9301 \
  --nominal --headless --no_plots
```

### 5.2 高度 latent oracle 诊断

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_jump_distill \
  --checkpoint_path legged_gym/logs/distill_jump_go2/<基础学生运行目录>/model_24000.pt \
  --num_envs 32 --num_gaps 1 --episodes 50 --episode_length 10 \
  --command_velocity 1.65 --seed 9301 \
  --nominal --headless --no_plots \
  --oracle_height_latent
```

判读：

- 无 oracle 差、oracle 高：教师控制骨干可用，主要瓶颈是深度 CNN latent；这是进入 DAgger 的典型信号。
- 两者都差：控制骨干或任务/评估配置也存在问题，先不要直接开始 DAgger。
- 无 oracle 已高：可先扩大高度、相机和动力学分布，再做鲁棒性训练。

## 6. DAgger 的原理

普通离线 BC 只包含教师正常状态：

```text
教师正常状态 -> 教师动作标签 -> 学生模仿
```

学生一旦因深度误差横向跑偏，就到达训练集中没有出现过的状态，错误会累积。

DAgger 数据来自学生实际轨迹：

```text
学生执行动作 -> 到达跑偏/临障状态 -> 教师读取同一状态并给出动作标签
```

因此，失败轨迹不是废数据；它们包含学生最需要学习的纠偏状态。训练时应混合：

- 原始教师成功数据：保持正常接近与越障动作；
- 每一轮 DAgger 数据：学习偏移、临障和失稳状态下的纠偏。

## 7. 两种 DAgger：离线（批量）与在线（实时）

| 项目 | 批量/离线 DAgger | 实时在线 DAgger |
| --- | --- | --- |
| 学生执行 | 先固定一个 checkpoint 采集 | 每轮均由当前学生执行 |
| 教师作用 | 为采集的学生状态标注 | 为当前仿真状态实时标注 |
| 参数更新 | 采集完成后离线训练 | 每轮采样后立即更新 |
| 速度 | 采集阶段要 PhysX；训练阶段很快 | 持续 PhysX + 相机 + 反传，通常明显更慢 |
| 优点 | 可审计、可重复训练、易筛 checkpoint | 状态分布可持续随学生改变 |
| 适合场景 | 当前 Jump 学生从 0% 开始、需排查问题 | 学生已能部分稳定运行，需要连续迭代 |

二者都需要仿真采样；“离线 DAgger”并不代表完全不跑仿真，而是采样与训练分离。一次训练请选择其中一种，不要把 `--offline_dataset_only` 与 `--online_dagger` 同时使用。

## 8. 推荐路径：批量/离线 DAgger（第 1 轮）

`collect.py` 是 DAgger 采集器；与 `1_collect.py` 不同，它支持“学生执行、教师标签”。

### 8.1 采集学生状态与教师标签

先指定基础学生的运行目录和 checkpoint：

```bash
export BASE_RUN=legged_gym/logs/distill_jump_go2/<基础学生运行目录>
export BASE_STUDENT="$BASE_RUN/model_24000.pt"
```

执行：

```bash
python legged_gym/legged_gym/scripts/collect.py \
  --task go2_jump_distill --headless \
  --load_run "$BASE_RUN" \
  --training_checkpoint_path "$BASE_STUDENT" \
  --teacher_prob 0.0 --action_std 0.0 \
  --num_envs 128 --seed 9301 --nominal \
  --output_dir legged_gym/logs/go2_jump_dagger_trajs \
  --target_trajectories 2000 \
  --target_timesteps 200000
```

关键参数：

- `--teacher_prob 0.0`：学生执行动作；教师只给标签。这才是纯学生状态 DAgger。
- 不要加 `--success_traj_only`：必须保存失败、出界和摔倒前的状态。
- `--action_std 0.0`：先使用确定性学生动作，便于诊断。
- `--nominal`：先对齐 nominal 评估环境。相机延迟仍按配置保留。

脚本会在输出父目录下生成一个带时间戳的子目录，例如：

```text
legged_gym/logs/go2_jump_dagger_trajs/Sep03_13-44-46_jump_...
```

后续训练必须使用这个**时间戳子目录**，不能只传父目录。

### 8.2 离线训练第 1 轮 DAgger

```bash
export DAGGER1_DIR=legged_gym/logs/go2_jump_dagger_trajs/<时间戳子目录>

python legged_gym/legged_gym/scripts/train.py \
  --task go2_jump_distill --headless \
  --checkpoint_path "$BASE_STUDENT" \
  --disable_ckpt_manipulator \
  --offline_dataset_only \
  --dataset_dir legged_gym/logs/go2_jump_distill_trajs \
  --dataset_dir "$DAGGER1_DIR" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --train_visual_actor_adapter \
  --num_envs 32 --learning_rate 3e-5 \
  --max_iterations 2000 --save_interval 200 \
  --run_name Jump_offline_dagger_visual_adapter
```

作用：训练深度 CNN 与 actor GRU（`memory_a`），保持最终动作 MLP 和速度估计器冻结，降低破坏教师控制骨干的风险。

注意：离线日志的 `Mean reward`、`Mean episode length` 是数据批次统计，不能视为当前策略的仿真成功率；最终应以 `1_play.py` 的无 oracle 成功率为准。

### 8.3 选择 checkpoint 并评估

对保存点进行同一协议评估。先用 100 回合筛选，而非只根据 loss 选模型：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_jump_distill \
  --checkpoint_path legged_gym/logs/distill_jump_go2/<DAgger训练运行目录>/model_25600.pt \
  --num_envs 32 --num_gaps 1 --episodes 100 --episode_length 10 \
  --command_velocity 1.65 --seed 9301 \
  --nominal --headless --no_plots
```

不要加入 `--oracle_height_latent` 或 `--oracle_lin_vel`。只有无 oracle 评估才代表真实部署学生。

## 9. 批量/离线 DAgger（第 2 轮及后续）

若第一轮后学生已能前进到障碍附近、偶尔越障，但仍大量摔倒，使用成功率最高的 checkpoint 再采一轮。以下以 `model_25600.pt` 为例：

```bash
export DAGGER1_RUN=legged_gym/logs/distill_jump_go2/<DAgger训练运行目录>
export BEST_STUDENT="$DAGGER1_RUN/model_25600.pt"

python legged_gym/legged_gym/scripts/collect.py \
  --task go2_jump_distill --headless \
  --load_run "$DAGGER1_RUN" \
  --training_checkpoint_path "$BEST_STUDENT" \
  --teacher_prob 0.0 --action_std 0.0 \
  --num_envs 128 --seed 9301 --nominal \
  --output_dir legged_gym/logs/go2_jump_dagger2_trajs \
  --target_trajectories 2000 \
  --target_timesteps 200000
```

之后用原始教师数据、第一轮与第二轮 DAgger 数据共同训练：

```bash
export DAGGER2_DIR=legged_gym/logs/go2_jump_dagger2_trajs/<时间戳子目录>

python legged_gym/legged_gym/scripts/train.py \
  --task go2_jump_distill --headless \
  --checkpoint_path "$BEST_STUDENT" \
  --disable_ckpt_manipulator \
  --offline_dataset_only \
  --dataset_dir legged_gym/logs/go2_jump_distill_trajs \
  --dataset_dir "$DAGGER1_DIR" \
  --dataset_dir "$DAGGER2_DIR" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --train_visual_actor_adapter \
  --num_envs 32 --learning_rate 3e-5 \
  --max_iterations 2000 --save_interval 200 \
  --run_name Jump_offline_dagger_round2
```

#python legged_gym/legged_gym/scripts/train.py \
  --task go2_jump_distill --headless \
  --checkpoint_path legged_gym/logs/distill_jump_go2/Sep03_15-10-29_Jump_offline_dagger_visual_adapter/model_25600.pt \
  --disable_ckpt_manipulator \
  --offline_dataset_only \
  --dataset_dir legged_gym/logs/go2_jump_distill_trajs \
  --dataset_dir legged_gym/logs/go2_jump_dagger_trajs/Sep03_13-44-46_jump_blockLength2.4_teacherProb0.0_randOrder_flat_fric0.0-2.0_Sep03_11-30-50 \
  --dataset_dir legged_gym/logs/go2_jump_dagger2_trajs/Sep03_15-47-56_jump_blockLength2.4_teacherProb0.0_randOrder_flat_fric0.0-2.0_Sep03_15-10-29 \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --train_visual_actor_adapter \
  --num_envs 32 --learning_rate 3e-5 \
  --max_iterations 2000 --save_interval 200 \
  --run_name Jump_offline_dagger_round2

每一轮均遵循：评估 -> 选择真实成功率最高 checkpoint -> 学生执行采集 -> 教师标注 -> 聚合所有数据离线训练 -> 再评估。

## 10. 可选路径：实时在线 DAgger

如果不采用批量采集/离线训练，而要直接实时 DAgger，可从基础学生开始：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_jump_distill --headless \
  --checkpoint_path legged_gym/logs/distill_jump_go2/<基础学生运行目录>/model_24000.pt \
  --disable_ckpt_manipulator \
  --online_dagger \
  --train_visual_actor_adapter \
  --teacher_act_prob 0.0 \
  --num_envs 128 \
  --learning_rate 3e-5 \
  --max_iterations 2000 \
  --save_interval 200 \
  --run_name Jump_online_dagger_visual_adapter
```

说明：

- `--online_dagger`：学生在 PhysX 中实际控制，教师每轮为这些状态提供标签，随后立即更新；
- `--teacher_act_prob 0.0`：不让教师替学生执行，确保状态真来自学生；
- 不要加 `--offline_dataset_only`；
- 在线方式持续运行仿真和相机，通常比批量离线方式慢很多。

## 11. 成功率、深度作用与高度能力的正确判读

若无 oracle 成功率从 0% 变为非零，并且失败位置从起点附近转移到障碍附近，说明学生深度 CNN 已开始产生有用信息；但这还不等于“已经鲁棒识别地形”。固定初始位置、命令速度和障碍位置也可能被策略当作时序线索。

要验证深度信息真正发挥作用，应在不改变 checkpoint 的前提下改变障碍高度或位置，并分别重复评估。建议高度扫描：

```text
0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40 m
```

每个固定高度至少 100 回合；以成功率不低于 80% 定义该高度为“稳定可越过”。不能用训练配置范围或训练集高度范围替代实测能力。

## 12. 常见错误

1. 把 `model_24000.pt` 当成教师：它是基础学生；教师是 `model_22000.pt`。
2. 在 DAgger 采集时加 `--success_traj_only`：会丢掉最有价值的失败纠偏状态。
3. 使用 `--teacher_prob 1.0`：会退化为教师示范采集，不能覆盖学生跑偏状态。
4. 用离线 loss 或平均 reward 判断最终效果：应以相同 seed、命令、障碍设置下的无 oracle `1_play.py` 成功率判断。
5. 将 `--num_gaps 4` 用于单 Jump 教师的能力验证：会改变赛道与成功判据。
6. 把数据集父目录作为 `--dataset_dir`：`collect.py` 生成带时间戳子目录，应传该子目录。
