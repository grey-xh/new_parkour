# 907 阶段 2：紧凑双 Gap 蒸馏数据集报告

状态：**完成并通过全量审计**  
完成日期：2026-09-07

## 1. 数据来源

任务：`go2_compact_two_gap_student_v2`

教师检查点：

```text
/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/compact_multi_gap_teacher_go2/Aug24_14-20-39_S5_FINAL_3G_width0.30-0.50_spacing0.30-1.00_fullRand/model_23400.pt
```

教师 SHA256：

```text
db3f57411c5ff36364cf07e0c0d490caee74953d6c5a8cd83dcaf7e1bc186e63
```

动作标签由确定性教师推理产生。数据包含教师成功和失败的完整回合，不包含未结束的残缺轨迹。

## 2. 数据路径

原始数据：

```text
legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2
```

正式几何隔离划分：

```text
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8
```

训练集：

```text
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/train
```

Held-out 集：

```text
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/heldout
```

正式划分已经写入 `go2_compact_two_gap_student_v2` 的训练配置。后续独立闭环测试仍应使用未参加采集的全新仿真种子。

## 3. 采集规模和分布

原始数据由种子 `9201`、`9202`、`9203`、`9204`、`9205` 采集，每个种子包含 8 个独立物理赛道，共 40 个物理几何组。

| 指标 | 结果 |
| --- | ---: |
| 完整轨迹 | 2650 |
| 总帧数 | 245622 |
| 成功轨迹 | 1748 |
| 失败轨迹 | 902 |
| 教师采集成功率 | 65.96% |
| 物理几何组 | 40 |
| 唯一速度值（1e-4 精度） | 1719 |
| 唯一动力学配置（1e-4 精度） | 320 |
| 深度新帧比例 | 20.33% |

覆盖范围：

| 参数 | 配置目标 | 实际覆盖 |
| --- | --- | --- |
| Gap 数量 | 恰好 2 个 | 恰好 2 个 |
| Gap 宽度 | 0.30–0.50 m | 0.3000–0.5000 m |
| 中间平台 | 0.30–1.00 m | 0.3000–0.9750 m |
| 速度指令 | 1.50–1.80 m/s | 1.5001–1.7998 m/s |
| 短平台占比 | 重点覆盖 ≤0.50 m | 77.78% |

动力学标签包含摩擦、质心三轴偏移、附加质量和 12 个电机强度，共 17 维。各维归一化取值均接近完整的 `[-1, 1]` 随机化范围。

## 4. 训练与 Held-out 划分

划分以完整物理几何指纹为单位，不按帧随机划分。指纹由两个 Gap 的宽度、中间平台长度和两个 Gap 的深度组成。

| Split | 轨迹 | 帧数 | 几何组 | 成功 | 失败 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2027 | 190500 | 32 | 1345 | 682 |
| Held-out | 623 | 55122 | 8 | 403 | 220 |

训练集和 Held-out 集的物理几何交集为空。Held-out 集覆盖 0.30–0.50 m 的 Gap 宽度、0.35–0.775 m 的平台间距，同时保留短平台重点场景。

## 5. 每帧数据

学生观测：

- `lin_vel`：只作为状态估计监督/替换目标，部署动作路径不得直接使用仿真真值；
- `ang_vel`、`projected_gravity`、`commands`；
- `dof_pos`、`dof_vel`、`last_actions`；
- `forward_depth`：48×64，按 `uint8` 压缩保存。

行为与回合字段：

- 教师 `actions`；
- `privileged_observations`；
- `rewards`、`dones`、`successes`、`timeouts`；
- 连续的 `episode_step`。

TTBE 辅助监督：

- 世界系和赛道系 base pose；
- base height、足端接触、接触数量、腾空和中间平台状态；
- 6-DoF ego-motion 及有效标志；
- 两个物理 Gap 的近沿、远沿、宽度、深度、朝向、有效性、未来性和几何可见性；
- 深度质量、`depth_is_new`、`depth_frame_age` 和 `depth_frame_id`；
- 17 维动力学配置标签。

特权字段仅用于教师标签、辅助损失和审计，不能拼接到部署 Actor 输入。

## 6. 时序与完整性审计结果

三个数据层级均通过 `validate_multi_gap_supervision.py` 全量审计：原始集、训练集和 Held-out 集。

- 所有轨迹仅在最后一帧出现 `done=True`；
- 成功标志只允许出现在成功轨迹最后一帧；
- 成功/失败数量与各自 metadata 完全一致；
- 所有 chunk 从第 0 帧开始且连续、无重叠、无缺口；
- 所有数值字段无 NaN/Inf；
- `episode_step` 连续；
- `depth_is_new` 与 `depth_frame_id` 的 47616 次变化零冲突；
- Gap 几何的逐帧 ego-motion 传播 P95 误差为 `4.30e-7 m`，最大误差为 `1.97e-6 m`；
- 动力学配置在单条 episode 内保持不变；
- 训练和 Held-out 几何无泄漏。

审计报告：

```text
legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2_validation.json
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/split_report.json
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/train_validation.json
legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/heldout_validation.json
```

## 7. 复现命令

运行命令前应使 `parkour` 环境中的 `ninja` 位于 `PATH`：

```bash
export PATH=/home/rx03118/miniconda3/envs/parkour/bin:$PATH
```

使用新种子断点续采：

```bash
/home/rx03118/miniconda3/envs/parkour/bin/python \
  legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_compact_two_gap_student_v2 \
  --checkpoint_path /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/compact_multi_gap_teacher_go2/Aug24_14-20-39_S5_FINAL_3G_width0.30-0.50_spacing0.30-1.00_fullRand/model_23400.pt \
  --output_dir legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2 \
  --num_envs 64 --terrain_cols 8 \
  --target_trajectories <新的累计目标数> \
  --max_attempts 4000 --episode_length 10 \
  --include_failures --seed <新种子> --headless
```

重新审计原始数据：

```bash
/home/rx03118/miniconda3/envs/parkour/bin/python \
  legged_gym/legged_gym/scripts/validate_multi_gap_supervision.py \
  legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2 \
  --output legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2_validation.json
```

重新创建正式划分时必须使用一个不存在的新输出目录：

```bash
/home/rx03118/miniconda3/envs/parkour/bin/python \
  legged_gym/legged_gym/scripts/split_trajectory_dataset.py \
  legged_gym/logs/go2_compact_two_gap_reactive_trajs/raw_v2 \
  legged_gym/logs/go2_compact_two_gap_reactive_trajs/<新划分名称> \
  --heldout-groups 8 --seed 8006
```

## 8. 下一阶段入口

阶段 3 应只使用正式 `train` 路径训练基础视觉学生，并用正式 `heldout` 路径选择离线候选。最终能力仍由无 oracle 的闭环仿真评估决定，不能用本数据集中的教师成功率或离线 loss 代替。
