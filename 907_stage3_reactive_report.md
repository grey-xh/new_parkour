# 907 阶段 3：双 Gap Reactive Student 训练报告

日期：2026-09-07

## 结论

阶段 3 已完成。已建立独立的双 Gap Reactive 任务，完成 200 轮离线动作蒸馏，
对中间检查点运行无 oracle 闭环筛选，并选定：

```text
/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1/model_150.pt
```

检查点 SHA-256：

```text
8254c9a99f0eaf22d34fcc36d8be3a24aedfa7e2937041e7e5c6ecbca7a66e91
```

该策略已经能够完成助跑、Gap1、平台过渡、Gap2 和最终落地，但通过率仍低于
最终验收目标。当前证据显示主要瓶颈是 Gap1 后的平台稳定和第二跳后的稳定落地，
下一阶段应先用 DAgger 覆盖学生实际到达的偏离状态，暂不直接引入 TTBE。

## 实现

- 新增任务 `go2_compact_two_gap_reactive_student_v1`。
- 学生网络为当前帧深度 CNN、状态估计器、Actor GRU 和动作 MLP。
- 策略动作输入仅含深度、本体感知和速度指令，不含高度扫描、Gap 几何真值、
  仿真真实线速度或教师隐藏状态。
- 环境复用阶段 2 的精确双 Gap 配置；每条赛道恰好包含两个物理 Gap。
- 教师控制骨干从 `model_23400.pt` 复制；首轮仅训练 `encoders.0` 深度编码器。
- 可训练参数为 337,536 / 1,764,092，占 19.13%。参数清单保存在训练目录的
  `trainable_parameters.json`。
- 使用 2,027 条训练轨迹、190,500 帧；循环序列从轨迹第 0 帧开始，训练约
  2.15 个完整数据遍历。
- 共训练 200 轮，每 25 轮保存检查点。动作蒸馏损失从 2.6021 降至 2.0970，
  记录到的最低值为第 120 轮的 1.9421。闭环结果表明最低 loss 或末轮模型并不
  自动对应最高通过率。

配置文件：

```text
legged_gym/legged_gym/envs/go2/go2_compact_two_gap_reactive_student_config.py
```

训练输出：

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1
```

## 闭环检查点筛选

所有评估均由学生控制关节，未启用任何 oracle 开关。名义条件用于快速筛选，
随后对候选模型在完整动力学、初始状态、观测延迟随机化下运行同种子对照。

| 检查点 | 模式 | 回合 | 双 Gap 成功 | 成功率 |
| --- | --- | ---: | ---: | ---: |
| model_25 | nominal | 32 | 2 | 6.25% |
| model_75 | nominal | 16 | 3 | 18.75% |
| model_100 | nominal | 32 | 1 | 3.12% |
| model_125 | nominal | 16 | 1 | 6.25% |
| model_150 | nominal | 32 | 3 | 9.38% |
| model_175 | nominal | 16 | 2 | 12.50% |
| model_200 | nominal | 32 | 2 | 6.25% |
| model_75 | randomized，seed 9401 | 64 | 7 | 10.94% |
| **model_150** | **randomized，seed 9401** | **64** | **14** | **21.88%** |

`model_150` 随机化评估的独立物理阶段计数如下。各阶段标志记录实际发生的
物理事件，并非强制嵌套漏斗；例如没有连续稳定五帧也可能越过 Gap2。

| 物理阶段 | 回合数 | 占 64 回合比例 |
| --- | ---: | ---: |
| 越过 Gap1 | 46 | 71.88% |
| Gap1 后平台连续稳定 | 23 | 35.94% |
| 稳定后接近 Gap2 | 22 | 34.38% |
| 越过 Gap2 | 24 | 37.50% |
| Gap2 后稳定落地成功 | 14 | 21.88% |

按事件交集计算的条件成功率为：平台稳定 / 已越过 Gap1 = 50.00%，接近 Gap2 /
已平台稳定 = 95.65%，越过 Gap2 / 已接近 Gap2 = 90.91%，最终稳定成功 /
已越过 Gap2 = 58.33%。最明显损失发生在 Gap1 落地与平台稳定之间，其次是 Gap2
后的稳定落地。

宽度分桶结果为 `[0.30, 0.40)` 8/39（20.51%），`[0.40, 0.50)` 6/25
（24.00%）。本次 64 回合没有持续 0.1 秒的位置、速度、力矩或动作限位；力矩和
动作限位命中帧均为 0。

评估输出：

```text
nominal model_150:
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1/student_evaluation/20260907_124437

randomized model_75:
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1/student_evaluation/20260907_125103

randomized model_150:
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1/student_evaluation/20260907_125358
```

## 复现命令

离线蒸馏：

```bash
export PATH=/home/rx03118/miniconda3/envs/parkour/bin:$PATH
python legged_gym/legged_gym/scripts/train.py \
  --task go2_compact_two_gap_reactive_student_v1 \
  --offline_dataset_only \
  --initialize_teacher_backbone \
  --freeze_teacher_backbone \
  --start_at_trajectory_beginning \
  --keep_latest_n_trajs 0 \
  --num_envs 64 \
  --run_name teacher23400_2g_reactive_BC_frozen_v1 \
  --headless
```

选定检查点随机化评估：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_compact_two_gap_reactive_student_v1 \
  --checkpoint_path /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/distill_compact_two_gap_reactive_student_go2/Sep07_12-33-21_teacher23400_2g_reactive_BC_frozen_v1/model_150.pt \
  --episodes 64 \
  --num_envs 16 \
  --seed 9401 \
  --headless
```

## 下一阶段入口

阶段 4 从 `model_150.pt` 开始 DAgger。第一轮应让学生控制环境、教师只提供动作
标签，并优先训练深度编码器及 Actor 的时序适配部分。评估仍使用无 oracle 双 Gap
闭环指标。只有在 DAgger 后第二跳相关失败仍表现为遮挡、旧帧或地形记忆丢失时，
才进入 TTBE 对照实验。
