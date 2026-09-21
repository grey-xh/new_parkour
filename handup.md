# Go2 Leap 教师准入、轨迹采集与学生蒸馏交接说明

更新时间：2026-07-29  
项目目录：`/home/rx03118/IsaacGym_Preview_4_Package/parkour`  
Conda 环境：`parkour`

## 1. 工作目标

本次工作围绕以下教师策略完成：

```text
legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt
```

完成内容：

1. 新增教师策略播放与准入测试脚本 `1_play.py`。
2. 对教师执行多随机种子、名义环境和随机化环境准入测试。
3. 新增只保存成功回合的轨迹采集脚本 `1_collect.py`。
4. 完成 2023 条成功轨迹采集及数据完整性修复。
5. 新增学生离线蒸馏配置 `1_go2_leap_distill_config.py`。
6. 修复原有 demonstration saver、RolloutDataset 和离线训练日志路径中的问题。
7. 使用项目自身的 `RolloutDataset` 完成数据读取验证。
8. 实际完成 1 个学生蒸馏更新，确认数据可以进入反向传播。

## 2. 最终结论

当前数据可以用于 Go2 Leap 学生策略的第一阶段离线行为克隆/策略蒸馏。

最终采集统计：

| 项目 | 结果 |
| --- | ---: |
| 尝试回合 | 2085 |
| 成功并保留的轨迹 | 2023 |
| 失败并拒收的轨迹 | 62 |
| 采集成功率 | 97.03% |
| 有效时序帧 | 219924 |
| 数据目录大小 | 约 955 MB |
| 教师 checkpoint SHA256 | `4c8a331b6cd233b6acb4b00b3ddfca28ad6bcd1af8bbcf72ca2531e5b2f51f43` |

数据目录：

```text
legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success
```

元数据：

```text
legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success/metadata.json
```

需要注意：这些都是教师成功状态分布上的轨迹，适合初始化学生，但不能替代后续学生独立评估和 DAgger 纠偏数据。

## 3. 教师准入测试

### 3.1 成功判定

`1_play.py` 使用实际沟槽起止位置，而不是固定世界坐标判断成功。成功需要：

- 机器人越过实际沟槽末端至少 `0.50 m`。
- 连续稳定 `5` 个仿真步。
- 至少 `1` 只脚产生接触。
- 足端接触力阈值为 `1.0 N`。
- 机身相对高度位于 `[0.15, 0.80] m`。
- 绝对 roll 不超过 `0.60 rad`。
- 绝对 pitch 不超过 `0.70 rad`。
- 在满足成功条件前没有触发跌倒或安全终止。

教师准入阈值为 `80%`。

### 3.2 实际测试结果

名义环境：

- seeds：`11, 12, 13, 14, 15`
- 每个 seed：`200` 回合
- 汇总：`1000 / 1000`
- 成功率：`100.00%`

随机化环境：

- seeds：`21, 22, 23, 24, 25`
- 每个 seed：`400` 回合
- 汇总：`1887 / 2000`
- 成功率：`94.35%`

随机化测试沟宽分桶：

| 沟宽 | 成功/尝试 | 成功率 |
| --- | ---: | ---: |
| `[0.30, 0.40) m` | 440/463 | 95.03% |
| `[0.40, 0.50) m` | 342/361 | 94.74% |
| `[0.50, 0.60) m` | 352/369 | 95.39% |
| `[0.60, 0.70) m` | 338/358 | 94.41% |
| `[0.70, 0.80) m` | 415/449 | 92.43% |

教师通过准入，可以作为成功轨迹采集的教师。

测试输出位于：

```text
legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/teacher_admission/
```

每个 seed 目录包含：

```text
summary.json
episodes.csv
proprioception.csv
```

`proprioception.csv` 包含关节位置、关节速度、动作、机身状态等逐步日志。

## 4. 轨迹数据内容

每条轨迹由一个或多个 `traj_<start>_<stop>.pickle` 文件组成。

学生观测字段：

| 字段 | 单帧维度 | 类型 |
| --- | ---: | --- |
| `obs_lin_vel` | 3 | `float32` |
| `obs_ang_vel` | 3 | `float32` |
| `obs_projected_gravity` | 3 | `float32` |
| `obs_commands` | 3 | `float32` |
| `obs_dof_pos` | 12 | `float32` |
| `obs_dof_vel` | 12 | `float32` |
| `obs_last_actions` | 12 | `float32` |
| `obs_forward_depth` | 3072，即 `1x48x64` | `uint8` |

训练加载后学生总观测维度：

```text
48 + 3072 = 3120
```

标签及审计字段：

| 字段 | 单帧维度 | 说明 |
| --- | ---: | --- |
| `actions` | 12 | 教师确定性动作标签 |
| `privileged_observations` | 279 | 教师高度扫描及本体特权观测 |
| `rewards` | 1 | 环境奖励 |
| `dones` | 1 | 回合终止标记 |
| `timeouts` | 1 | 终止型 timeout 标记 |
| `successes` | 1 | 成功终止标记，通常只在末 chunk 中出现 |

深度图通过 `normalized_image` 压缩为 `uint8`，加载时恢复为 `float32`，可以显著减小磁盘占用。

完整性验证结果：

- 2023 个有效轨迹目录。
- 0 个空轨迹目录。
- 所有 chunk 文件帧号连续。
- 所有轨迹最后一帧均为 `done=True`。
- 所有轨迹最后一帧均为 `success=True`。
- `timeout` 和 `success` 不再出现在非终止帧。
- 动作及特权观测不存在 NaN/Inf。
- 轨迹长度最小 88 帧，平均约 108.71 帧，最大 270 帧。
- 失败轨迹编号会留下空洞，因此目录编号不连续是正常现象。

## 5. 采集沟宽覆盖

当前元数据中的分桶统计为：

| 沟宽 | 成功/尝试 | 成功率 |
| --- | ---: | ---: |
| `[0.30, 0.40) m` | 356/365 | 97.53% |
| `[0.40, 0.50) m` | 352/363 | 96.97% |
| `[0.50, 0.60) m` | 481/497 | 96.78% |
| `[0.60, 0.70) m` | 376/391 | 96.16% |
| `[0.70, 0.80) m` | 325/333 | 97.60% |

这些分桶不包含最早一次中断前的 136 次尝试，因为一次 Isaac Gym native crash 覆盖了旧分桶统计；总体尝试数、成功数、失败数和所有已保存轨迹仍已恢复并校验正确。

## 6. 新增文件

### `legged_gym/legged_gym/scripts/1_play.py`

用途：

- 加载指定教师 checkpoint。
- 支持 GUI 播放和 headless 批量测试。
- 输出教师通过率和沟宽分桶通过率。
- 输出每回合 CSV。
- 输出指定环境的关节位置、速度、动作和机身本体日志。
- 支持名义环境与随机化环境。
- checkpoint 使用 `map_location` 并严格加载模型权重。
- `--seed` 同时写入环境配置，确保多 seed 测试真实生效。

### `legged_gym/legged_gym/scripts/1_collect.py`

用途：

- 加载固定教师 `model_22000.pt`。
- 使用教师 `act_inference` 生成确定性动作标签。
- 使用 `RobotFieldNoisy` 生成学生深度图和本体观测。
- 只保存显式 `success=True` 的完整轨迹。
- 默认目标 2000 条，最多尝试 4000 回合。
- 记录 checkpoint 路径与 SHA256。
- 记录成功率、失败原因和沟宽分桶。
- 支持从已有数据目录继续采集。
- 正常中断时删除活动中的不完整轨迹。
- 启动时清理由 native crash 遗留的空目录。
- 在 GPU rollout buffer 分配前持久化恢复统计。

### `legged_gym/legged_gym/envs/go2/1_go2_leap_distill_config.py`

用途：

- 注册使用成功轨迹数据集的 V1 学生蒸馏配置。
- 学生使用 `forward_depth` 卷积编码器。
- 教师使用 `height_measurements` MLP 编码器。
- 线速度由学生 estimator 预测并以 `replace_state_prob=1.0` 替换。
- 使用 `TwoStageRunner` 和离线 `RolloutDataset`。
- `using_ppo=False`，执行纯离线动作蒸馏。
- 使用确定性教师动作标签。
- 从教师 checkpoint 热启动非视觉网络部分。
- 通过 `replace_encoder0` 仅重新初始化学生视觉编码器。
- 默认选择最新 2000 条轨迹。
- `starting_frame_range=[0, 1]`，保留完整 RNN 历史。
- 本机 8 GB GPU 的默认训练环境数设为 32。

### `handup.md`

即本文档。

## 7. 修改文件

### `legged_gym/legged_gym/envs/__init__.py`

本次相关改动：

- 使用 `importlib` 加载文件名以数字开头的配置模块。
- 注册新任务：

```text
go2_leap_distill_v1
```

- 任务环境类为 `RobotFieldNoisy`。

注意：该文件原先已有其他未提交改动，本次只负责 V1 配置的 import 和注册。

### `rsl_rl/rsl_rl/runners/demonstration.py`

修复内容：

- 新增 `successes` transition buffer。
- 保存显式成功标记。
- `success_traj_only=True` 时依据 `successes` 准入，不再把普通 timeout 当作成功。
- `timeouts/successes` 与 `done` 做逻辑与，消除环境 `extras` 遗留导致的非终止假标记。
- 修复失败轨迹删除后的帧数回退。
- 原问题是直接对 `000064.pickle` 调用 `int()`，异常又被吞掉，导致 `total_timesteps` 虚高。

### `rsl_rl/rsl_rl/storage/rollout_files/rollout_dataset.py`

修复内容：

- 只加载符合 `traj_<start>_<stop>.pickle` 的合法 chunk。
- 忽略轨迹目录里的可视化文件等附加文件。
- 删除把每条轨迹首帧强制改成 `done=True` 的错误行为。
- 每次填充 transition 前清空 timeout 缓存。
- 修复读取键名由错误的 `timeout` 改为数据中的 `timeouts`。

### `rsl_rl/rsl_rl/runners/on_policy_runner.py`

修复内容：

- 将错误的 `for k. v` 修正为 `for k, v`。
- 离线蒸馏没有 PPO value/surrogate loss 时，不再强制访问这两个键。
- 避免首个离线训练迭代在日志分支中报错。

### 数据集 `metadata.json` 及 pickle

结构化数据修复：

- 将 `total_timesteps` 校正为实际文件帧数 `219924`。
- 清理 711 个 chunk 中的遗留终止标记。
- 删除 1323 个非终止帧上的错误 timeout 标记。
- 成功末帧和动作标签没有改变。

## 8. 依赖和仓库状态说明

当前仓库在本次工作开始前已经存在多处未提交或未跟踪文件。不要把 `git status` 中的全部变化都归到本次工作。

V1 配置依赖以下现有配置：

```text
legged_gym/legged_gym/envs/go2/go2_leap_distill_config.py
```

该文件当前也是未跟踪文件。转移代码或创建 commit 时必须一并确认它已纳入版本控制，否则 `1_go2_leap_distill_config.py` 无法导入父配置。

本次未处理或回退其他用户改动，例如：

- `go2_leap_config.py`
- `legged_robot_field.py`
- `legged_robot_noisy.py`
- 原始 `collect.py`、`play.py`
- 其他 go1/go2 distill 配置
- 已删除的 deploy/sim2sim 文件

## 9. 环境准备

```bash
cd /home/rx03118/IsaacGym_Preview_4_Package/parkour
conda activate parkour
```

教师 checkpoint：

```bash
TEACHER=/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt
```

## 10. 教师播放与日志指令

单环境 GUI 播放：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap \
  --checkpoint_path "$TEACHER" \
  --num_envs 1 \
  --episodes 20 \
  --seed 1
```

Headless 名义环境测试：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap \
  --checkpoint_path "$TEACHER" \
  --headless \
  --sim_device cpu \
  --pipeline cpu \
  --num_envs 128 \
  --episodes 200 \
  --seed 11 \
  --nominal \
  --output_dir legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/teacher_admission/nominal_seed_11
```

Headless 随机化环境测试：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap \
  --checkpoint_path "$TEACHER" \
  --headless \
  --sim_device cpu \
  --pipeline cpu \
  --num_envs 128 \
  --episodes 400 \
  --seed 21 \
  --output_dir legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/teacher_admission/randomized_seed_21
```

批量多 seed 可以分别运行 `11-15` 和 `21-25`。

## 11. 轨迹采集指令

推荐在本机使用 64 个环境采集，显存余量更安全：

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$TEACHER" \
  --headless \
  --num_envs 64 \
  --target_trajectories 2000 \
  --max_attempts 4000 \
  --min_success_rate 0.80 \
  --seed 42
```

实际完成最终数据时使用了 96 个环境：

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --headless \
  --num_envs 96 \
  --target_trajectories 2000 \
  --max_attempts 4000 \
  --seed 42
```

如果继续扩充现有数据，例如扩充到 2500 条：

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --headless \
  --num_envs 64 \
  --target_trajectories 2500 \
  --max_attempts 5000 \
  --seed 43
```

如需写入新目录：

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --headless \
  --num_envs 64 \
  --target_trajectories 2000 \
  --output_dir /path/to/new_dataset
```

不要在 `1_collect.py` 正在写同一目录时启动蒸馏读取该目录。

## 12. 正式蒸馏指令

默认使用 32 个环境，这是本机 8 GB GPU 已验证可完成反向传播的配置：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless
```

显式指定环境数和运行名：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --num_envs 32 \
  --run_name Leap_teacher22000_successBC
```

配置从教师 `model_22000.pt` 恢复迭代号。项目的 `max_iterations` 表示“额外训练多少轮”，不是最终迭代号：

- 默认 `max_iterations=60000` 将从 22000 继续训练 60000 轮，最终约到 82000。
- 如果目标是最终到 60000，应传入 `--max_iterations 38000`。

示例：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --num_envs 32 \
  --max_iterations 38000 \
  --run_name Leap_teacher22000_to60000
```

## 13. 已执行的采集与显存测试

### CPU 采集测试

CPU PhysX 可以运行教师准入测试，但带 GPU camera tensor 的 `RobotFieldNoisy` 轨迹采集不能使用纯 CPU。

### GPU 采集测试

实际测试过程：

| 环境数 | 结果 |
| ---: | --- |
| 8 | 采集 smoke test 通过，8/8 成功 |
| 64 | 稳定采集，首次中断前保存 133 条 |
| 256 | Isaac Gym 创建大量相机时 native segmentation fault |
| 128 | 第一帧深度噪声处理 CUDA OOM |
| 96 | 稳定续采并完成 2023 条成功轨迹 |

96 环境运行时显存约 `7.7/8.2 GB`，余量很小。其他进程占用 GPU 时推荐使用 64。

### 蒸馏显存测试

| 环境数 | 结果 |
| ---: | --- |
| 64 | 数据加载成功，但卷积反向传播申请额外 166 MB 时 OOM |
| 32 | 完成 1 个完整离线蒸馏更新并保存模型 |

因此 V1 配置默认训练环境数最终设为 32。

## 14. 已执行的端到端蒸馏 smoke test

执行命令：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --num_envs 32 \
  --max_iterations 1 \
  --run_name Leap_teacher22000_dataset_smoke32
```

结果：

```text
RolloutDataset: 2023 trajectories found. 219924 timesteps in total.
distillation_loss = 2.5745
estimator_loss    = 1.9346
total_loss        = 4.5091
throughput        = 860 steps/s
```

输出目录：

```text
legged_gym/logs/distill_leap_go2_v1/Jul29_17-14-29_Leap_teacher22000_dataset_smoke32/
```

生成的 smoke checkpoint：

```text
model_22001.pt
```

该模型只验证训练链路，不应作为最终学生策略。

64 环境失败测试日志位于：

```text
legged_gym/logs/distill_leap_go2_v1/Jul29_17-13-29_Leap_teacher22000_dataset_smoke/
```

## 15. 已执行的软件验证

完成以下检查：

1. `py_compile` 检查新增及修改 Python 文件。
2. 对全部轨迹末 chunk 扫描 shape、dtype、NaN/Inf 和终止标记。
3. 对所有 chunk 扫描 `timeout => done` 和 `success => done` 不变量。
4. 使用项目自身 `RolloutDataset` 读取最新 2000 条轨迹。
5. 读取 160 步、4 环境连续 batch 并跨过真实回合边界。
6. 验证 batch shape：

```text
observation            (160, 4, 3120)
privileged_observation (160, 4, 279)
action                 (160, 4, 12)
```

7. 实际创建学生、加载教师、替换视觉编码器并完成一次 optimizer update。

## 16. 后续建议

1. 先使用当前 2023 条成功轨迹完成离线 BC 蒸馏。
2. 定期保存 student checkpoint，并用独立学生播放脚本测试，不能使用教师成功率替代学生成功率。
3. 对学生失败状态执行 DAgger：让学生产生状态，教师为这些状态重新标注动作。
4. DAgger 应重点覆盖起跳过早/过晚、横摆偏差、深度噪声、落地不稳和接近跌倒的恢复状态。
5. 评估时继续按 `0.30-0.80 m` 沟宽分桶，避免总体成功率掩盖宽沟退化。
6. 最终部署前增加相机延迟、深度缺失、IMU/关节噪声和控制延迟测试。

当前成功轨迹数据适合作为学生的初始化数据集，但纯 success-only BC 存在 covariate shift。最终可靠策略建议采用“成功轨迹 BC + 学生独立评估 + DAgger 纠偏”的流程。

## 17. 本次新增和修改的文件名清单

### 17.1 新增文件

```text
handup.md
legged_gym/legged_gym/scripts/1_play.py
legged_gym/legged_gym/scripts/1_collect.py
legged_gym/legged_gym/envs/go2/1_go2_leap_distill_config.py
```

### 17.2 修改的源码文件

```text
legged_gym/legged_gym/envs/__init__.py
rsl_rl/rsl_rl/runners/demonstration.py
rsl_rl/rsl_rl/runners/on_policy_runner.py
rsl_rl/rsl_rl/storage/rollout_files/rollout_dataset.py
```

### 17.3 修改的数据文件

```text
legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success/metadata.json
legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success/trajectory_*/traj_*.pickle
```

其中共有 711 个 pickle chunk 被结构化校正，只修改了非终止帧上遗留的 `timeouts` 标记，没有改变深度观测、教师动作、成功末帧或其他训练标签。

### 17.4 本次生成的测试与数据输出

```text
legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/teacher_admission/
legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success/
legged_gym/logs/distill_leap_go2_v1/Jul29_17-13-29_Leap_teacher22000_dataset_smoke/
legged_gym/logs/distill_leap_go2_v1/Jul29_17-14-29_Leap_teacher22000_dataset_smoke32/
```

### 17.5 必须一并保留的现有依赖文件

以下文件不是本次新增或修改，但新配置直接依赖它，转移或提交代码时必须确认该文件存在：

```text
legged_gym/legged_gym/envs/go2/go2_leap_distill_config.py
```
