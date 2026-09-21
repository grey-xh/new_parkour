# Multi-gap 学生网络骨架

`go2_multi_gap_leap` 已切换到 `MultiGapStudentPolicy` 和
`MultiGapDistillationTPPO`。教师任务 `go2_multi_gap_leap_teacher` 不受影响。

## 前向数据流

```text
45 维本体感知历史 -> GRU -> 线速度、6DoF 运动/不确定度、接触概率、机体高度
深度图 -> CNN -> 当前 Gap 几何/可见置信度 + 深度质量/帧状态
历史 Gap + 运动估计 -> 当前机器人坐标系中的传播 Gap
当前视觉 + 传播 Gap + 深度质量 + 接触/高度/运动不确定度 -> 逐 Gap 可靠性门控
门控融合 Gap -> 32 维地形编码 -> 原有循环 Actor -> 12 维动作
```

Gap 记忆、置信度和上一帧深度特征属于策略循环隐藏状态，因此会被 rollout
storage 与 Actor/Estimator 的 GRU 隐藏状态一起保存、按轨迹恢复和在 episode reset
时清零。策略前向不读取 auxiliary ground truth。

## 专用监督损失

`MultiGapDistillationTPPO` 除原有教师动作蒸馏和线速度估计损失外，消费数据集的
auxiliary 字段并计算：

- `ego_motion_loss`：本体历史估计的 6DoF 帧间运动；
- `motion_uncertainty_loss`：从自运动误差学习的 6DoF 异方差不确定度；
- `contact_state_loss`：四足接触概率；
- `base_height_loss`：track 坐标系机体高度；
- `gap_visual_loss`：当前可见 Gap 的视觉几何；
- `gap_memory_loss`：传播后的历史 Gap 几何；
- `gap_fused_loss`：门控融合后的未来 Gap 几何；
- `gap_visibility_loss`：视觉 Gap 置信度；
- `reliability_gate_loss`：由视觉误差与传播误差构造的软 oracle 门控；
- `depth_quality_loss`：当前深度质量；
- `depth_frame_loss`：新帧概率和图像帧龄。

各项系数在
`legged_gym/envs/go2/go2_multi_gap_leap_config.py` 的 `algorithm` 中设置。

## 当前边界

这是可训练、可保存 checkpoint 的正式骨架，不是已蒸馏完成的学生模型。正式训练前
仍需使用新 multi-gap 教师采集包含 auxiliary 字段的数据，并通过
`validate_multi_gap_supervision.py` 验证数据集。训练时使用任务名：

```bash
python legged_gym/legged_gym/scripts/train.py --task go2_multi_gap_leap
```
