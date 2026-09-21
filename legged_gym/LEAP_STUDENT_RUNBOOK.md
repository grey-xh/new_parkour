# Go2 Leap 深度学生策略：训练与部署验收手册

本文档对应 `go2_leap_distill_v1`。2026-08-03 起，当前目标限定为 Isaac Gym
平整跑道上的深度学生跨沟；Perlin、MuJoCo 和实机不在当前范围内。

1. Isaac Gym 特权观测教师策略；
2. 深度图 + 本体感知学生策略；
3. DAgger 闭环蒸馏；
4. 关闭 Perlin 后做多 seed 闭环验收。

## 最新正式验收（2026-08-03）

用户已将当前阶段目标明确为多 seed 聚合成功率 **>=60%**。新一轮 seed 31
物理沟槽 DAgger 数据收集和加权离线续训后，以下 checkpoint 已通过：

```text
/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/distill_leap_go2_v1/Aug03_14-37-46_flat_physical_dagger07_seed31_from24600/model_25000.pt
```

正式评测条件为关闭 Perlin、保留其余训练随机化、命令速度 1.65 m/s、
seeds 21/22/23、每个 seed 120 回合。结果分别为 57/120（47.50%）、
88/120（73.33%）和 84/120（70.00%），聚合 **229/360 = 63.61%**。
这比修正后的 `model_23800` 基线 160/360（44.44%）提高 19.17 个百分点。

聚合沟宽分桶为：0.3～0.4 m 93.10%、0.4～0.5 m 95.56%、0.5～0.6 m
74.63%、0.6～0.7 m 42.39%、0.7～0.8 m 43.88%。当前总体目标已完成，
但 0.6～0.8 m 宽沟仍是下一阶段提高鲁棒性的重点。脚本若仍显示旧的
`threshold 80.0%` 失败提示，不影响本次按用户确认的 60% 门槛验收。

数据收集脚本同时修复了加载旧 run 时 `--seed` 被保存配置覆盖的问题；后续
DAgger 收集应确认启动日志中的 `Setting seed` 与命令行参数一致。

## 当前基线（2026-08-03 物理沟槽修正后）

以下内容保留为本轮续训之前的历史基线；当前最佳结果以上一节为准。

`model_23800.pt` 是当前正式多 seed 基线，但它还没有通过物理沟槽验收：

- `go2_leap_distill_v1` 默认关闭赛道内部和边界 Perlin；
- 沟宽仍随机为 0.3～0.8 m，沟深仍随机为 0.4～0.8 m；
- 保留动力学、初始状态和本体感知延迟随机化；
- 原来报告的 seeds 21/22/23、546/600 = 91.00% **已作废**；
- 原因是关闭 Perlin 时底部整张平面碰撞体覆盖了负高度沟槽，
  策略实际是在“被填平的沟”上行走；
- 修正为仅在赛道外边界添加平面后，seeds 21/22/23 的正式物理验证为
  160/360 = **44.44%**；各 seed 分别为 32.50%、50.00%、50.83%；
- 聚合分桶为 0.3～0.4 m：20/39，0.4～0.5 m：20/37，
  0.5～0.6 m：42/74，0.6～0.7 m：46/95，0.7～0.8 m：32/115；
- 最宽沟成功率仅 27.83%，宽沟明显未达标；
- 当前“平整跑道跨沟”目标**尚未完成**，需先筛选已有 checkpoint，
  若仍不足则采集真实平地沟槽 DAgger 数据续训。

相同 seed 21、16 环境、32 回合的 checkpoint 快速筛选：

| checkpoint | 成功/回合 | 成功率 | 0.7～0.8 m |
|---|---:|---:|---:|
| `model_23800` | 12/32 | 37.50% | 3/14 = 21.43% |
| `model_24000` | 10/32 | 31.25% | 0/11 = 0.00% |
| **`model_24200`** | **17/32** | **53.12%** | **3/12 = 25.00%** |
| `model_24800` | 16/32 | 50.00% | 1/14 = 7.14% |
| `model_27200` | 10/32 | 31.25% | 1/13 = 7.69% |

因此 `model_24200` 是当前最佳续训起点，但 53.12% 仍未通过 80%
阶段门槛，不能宣称已达到教师策略的成功率。
另一项修正后的 120 回合消融显示：`model_23800` 固定初态、关闭
动力学随机化但保留本体延迟时仍只有 46/120 = 38.33%，最宽沟
0/18。因此不能靠简单关闭随机化解决，必须补学生真实沟槽失败状态。
真实沟槽 nominal 对照中，教师为 120/120，学生仅 7/120，学生在
0.6～0.8 m 为 0/52。nominal 同时把学生本体延迟归零，但深度仍有延迟，
所以 7/120 还包含训练分布外的时序失配；保留训练时延迟后的 46/120
仍证明当前学生没有稳定学会宽沟 leap。

教师 `model_22000.pt`：

- 旧 nominal 1000/1000：**已作废**，当时无 Perlin 沟槽被填平；
- Perlin randomized：1887/2000，94.35%（物理沟槽有效）
- randomized 最差沟宽分桶：92.43%
- 修正后平地物理沟槽 seed 21、原教师宽初态快速测试：
  24/32 = 75.00%，8 次失败均是早期越界而非掉沟；
- 固定初态、保留动力学随机化时：**32/32 = 100%**，五个沟宽分桶
  全部 100%。蒸馏任务本身已将初始 yaw 限制在 ±0.1 rad，因此教师
  可作为新平地物理沟 DAgger 的标签源。

原始 `go2_leap` 未显式设置 reset yaw，会默认采样 `[-pi, pi]`；蒸馏 v1
任务为 `[-0.1, 0.1]`。两套任务未统一 reset 范围时，不要直接比较
randomized 百分比。

学生静态 BC `model_23200.pt`：

- 旧 nominal 79/80：已作废（沟槽被填平）
- randomized：12/115，10.43%
- 0.7–0.8 m 沟：0/17

第一轮闭环 DAgger 学生 `model_23800.pt`：

- 旧 nominal 79/80：已作废（沟槽被填平）
- randomized：44/120，36.67%
- 关闭 Perlin、保留其余随机化：63/64，98.44%
- 保留 Perlin、固定初始状态：17/64，26.56%
- 关闭动力学随机化、保留 Perlin：20/64，31.25%

其中“关闭 Perlin、63/64”同样受到沟槽被底部平面填平的影响，
不能证明学生已经学会跨沟。DAgger v1 相对原 randomized 测试有进步，
但在修正后的平整物理沟槽上正式三种子成功率仍只有 44.44%。

历史 Perlin 针对性续训候选 `model_24800.pt`：

- nominal 尚未重新做完整门槛评测；
- randomized（seed 31）：47/120，39.17%；
- 0.7–0.8 m 沟：3/23，13.04%；
- 相比 `model_23800.pt` 总成功率只增加 2.50 个百分点，尚不能视为可靠跃升；
- 当前仍远低于进入 MuJoCo 所需的 randomized >=90%，不能用于实机。

虽然 MSE 续训把 Perlin 条件下的最宽沟从 4.55% 提高到 13.04%，但离线动作误差
下降没有转化成足够的闭环收益。这段结果仅作为历史记录；当前平整沟槽目标不再
继续 Perlin DAgger。

## 1. 何时停止一次训练

静态数据或一批 DAgger 数据约完成 1–2 个 raw pass 后就应暂停评测。
本项目中一次更新读取：

```text
frames_per_iteration = num_envs × num_steps_per_env
raw_pass_iterations = 数据集总帧数 / frames_per_iteration
```

例如 `num_envs=24`、`num_steps_per_env=32` 时，每次更新读取 768 帧；
`num_envs=32` 时每次读取 1024 帧。

每 200 次更新保存 checkpoint。不要把 `max_iterations=60000` 当作必须跑完的
目标；它只是上限。连续三个 checkpoint 的 randomized 成功率不再改善时应停止，
改变数据分布或采样方法。

## 2. Isaac Gym 验收门槛

每个候选 checkpoint 先跑 nominal，再跑 randomized。建议门槛：

| 阶段 | 回合数 | 总成功率 | 最差 0.1 m 沟宽分桶 |
|---|---:|---:|---:|
| BC 冒烟 | nominal 100 | >=95% | >=90% |
| DAgger 进展 | randomized 500，至少 3 seeds | >=80% | >=70% |
| 进入 MuJoCo | randomized 1000，至少 5 seeds | >=90% | >=85% |
| 实机候选 | randomized 2000，至少 5 seeds | >=92% | >=88% |

实机候选还应满足：

- 相对教师 randomized 成功率差距不超过 3–5 个百分点；
- 失败不能集中在到沟前失稳；
- 无 NaN/Inf；
- 动作、关节位置、速度和力矩没有持续撞限；
- nominal 性能没有因 DAgger 明显遗忘。

评测示例：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path /absolute/run/model_N.pt \
  --headless --num_envs 32 --episodes 500 \
  --episode_length 8 --command_velocity 1.65 \
  --seed 31 --no_plots
```

加 `--nominal` 运行 nominal 门槛。可以用
`summarize_leap_evaluations.py` 汇总多个 seed。

单环境 GUI 同时查看物理沟槽、相机位置和学生实际使用的 48×64 深度输入：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path /absolute/run/model_N.pt \
  --num_envs 1 --episodes 20 --seed 21 \
  --disable_perlin --show_depth --slow 0.02
```

## 3. 修正后的下一步：真实平地沟槽 DAgger

学生执行动作，教师始终提供标签。不要使用 `--success_traj_only`，失败和恢复状态
正是 DAgger 的核心数据。

```bash
python legged_gym/legged_gym/scripts/collect.py \
  --task go2_leap_distill_v1 --headless --num_envs 32 \
  --load_run /absolute/student_run \
  --teacher_prob 0.0 --action_std 0.0 \
  --disable_perlin \
  --target_trajectories 500 \
  --output_dir /absolute/go2_leap_dagger_trajs
```

使用当前验收模型执行并保留成功、失败全部轨迹，重点增加 0.7～0.8 m 沟和到沟前
失稳样本。不要使用 `--perlin_only`，也不要继续读取旧 Perlin 数据作为主要续训集。

续训时：

- 从当前最佳学生 checkpoint 恢复；
- 使用 `--disable_ckpt_manipulator`，不能重新初始化视觉 encoder；
- success-only 教师集和 DAgger 集共同训练；
- 循环学生使用 `--start_at_trajectory_beginning`；
- `--keep_latest_n_trajs 0` 保留明确指定的全部数据；
- 如果 DAgger 数据不足，可重复指定其 `--dataset_dir` 来提高采样权重。

首轮建议使用 `--num_learning_epochs 2 --learning_rate 1e-4`，避免对小型
循环序列 batch 在同一轮内重复拟合 8 次。例如：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 --headless --offline_dataset_only \
  --num_envs 32 --resume --load_run /absolute/best_student_run \
  --checkpoint N --max_iterations 400 \
  --run_name flat_physical_dagger_from_N \
  --disable_ckpt_manipulator \
  --dataset_dir /absolute/teacher_success_data \
  --dataset_dir /absolute/new_flat_physical_dagger_data \
  --dataset_dir /absolute/new_flat_physical_dagger_data \
  --keep_latest_n_trajs 0 --start_at_trajectory_beginning \
  --distill_target mse_sum --num_mini_batches 2 \
  --num_learning_epochs 2 --learning_rate 1e-4
```

每轮只跑约 1–2 个混合数据 raw pass，然后重新做 randomized 评测。只有闭环成功率
提升才进入下一轮；离线 loss 下降但成功率不升时，应调整 DAgger 权重、序列起点或
采集分布。

## 4. 导出与 MuJoCo（历史参考，当前不执行）

导出自包含 3120 维学生模型：

```bash
python legged_gym/legged_gym/scripts/export_leap_student.py \
  --checkpoint /absolute/run/model_N.pt \
  --output /absolute/export/go2_leap_student.pt
```

必须把相邻的 `go2_leap_student.metadata.json` 与模型一起部署。它包含观测布局、
归一化、相机、传感器延迟、控制频率、PD 参数和默认关节角。

MuJoCo 测试：

```bash
MUJOCO_GL=egl python \
  legged_gym/legged_gym/scripts/deploy_leap_student_mujoco.py \
  --policy /absolute/export/go2_leap_student.pt \
  --gap_width 0.55 --gap_depth 0.60 --duration 8
```

MuJoCo 验收顺序：

1. 平地 20 秒稳定直行；
2. 0.3 m 沟 nominal；
3. 0.5 m 沟 nominal；
4. 0.8 m 沟 nominal；
5. 对沟宽、沟深、摩擦、质量、质心、相机姿态和延迟做随机化；
6. 每个档位至少 100 回合，最终总成功率 >=90%，最难档 >=85%。

## 5. 实机前置条件

只有 Isaac randomized 和 MuJoCo 都通过后才上机器人。实机必须逐级放开：

1. 架空检查关节顺序、方向、零位和动作限幅；
2. 吊架站立与急停；
3. 平地低速、再到训练速度；
4. 使用软垫/假沟做视觉触发测试；
5. 从 0.3 m 沟开始，每档人工确认后再增宽；
6. 全程记录原始深度、预处理深度、本体观测、动作、目标角和实际力矩。

实机运行时必须复现：

- 50 Hz 策略；
- 10 Hz 深度刷新；
- 训练时深度裁剪、缩放和归一化；
- 本体与深度延迟；
- 训练关节顺序；
- `target = default_joint_angle + 0.5 × action`；
- `Kp=40`、`Kd=1` 以及 Go2 电机力矩限幅；
- 每次复位调用策略 `reset()`。
