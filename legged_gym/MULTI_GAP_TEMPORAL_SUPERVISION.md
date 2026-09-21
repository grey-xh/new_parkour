# Go2 Multi-Gap 时序监督数据接口

任务名：`go2_multi_gap_leap`。它使用三个连续 leap Gap、原 48+3072 维
Student observation，以及原 279 维 Teacher privileged observation。所有
ground truth 均通过独立 auxiliary 通道保存，不会进入策略输入。

该任务中的三个 Gap 各自保留 `0.3--0.8 m` 的独立随机宽度，同时通过区块内
可变起点让前一个 Gap 的远沿到下一个 Gap 的近沿严格为 `1.0 m`。末尾额外生成
一个平坦落地区块。该布局开关只由 `go2_multi_gap_leap` 启用，原始 Leap 任务的
BarrierTrack 行为不变。

## 采集 Teacher 时序数据

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_multi_gap_leap \
  --checkpoint_path /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt \
  --headless --num_envs 32 \
  --episode_length 12 \
  --target_trajectories 200 \
  --max_attempts 300 \
  --min_success_rate 0.8
```

默认输出目录：

```text
legged_gym/logs/go2_multi_gap_leap_trajs/
  teacher_model_22000_temporal_supervision/
```

每个 `traj_*.pickle` 在原字段之外保存：

```text
aux_base_pose_world       [T, 7]
aux_base_pose_track       [T, 6]
aux_base_height_gt        [T, 1]
aux_contact_state_gt      [T, 4]
aux_ego_motion_gt         [T, 6]
aux_ego_motion_valid      [T, 1]
aux_gap_geometry_gt       [T, K, 7]
aux_gap_valid_gt          [T, K]
aux_gap_future_gt         [T, K]
aux_gap_visible_gt        [T, K]
aux_depth_quality         [T, 6]
aux_depth_is_new          [T, 1]
aux_depth_frame_age       [T, 1]
aux_depth_frame_id        [T, 1]
aux_episode_step          [T, 1]
```

其中 `K=3` 由任务配置决定；代码中的处理接口仍按 metadata 动态读取，不依赖
固定字段尺寸。

`contact_state_gt` 按配置中的四足 body 顺序保存，判定阈值默认为足端竖直接触力
`1.0 N`，并使用“当前或上一物理步接触”抑制 PhysX 单帧抖动。
`base_height_gt` 是机体在 BarrierTrack 环境坐标系中的 z 高度。它们只作为
学生状态估计头的训练标签。运动不确定度不需要人工 GT：网络输出 6DoF 对数方差，
由 `ego_motion_gt` 的异方差高斯损失学习。

旧版 multi-gap 数据若缺少 `base_height_gt/contact_state_gt`，不能用于当前正式蒸馏，
需要重新采集；校验器会明确报告缺失字段。

## 校验数据

```bash
python legged_gym/legged_gym/scripts/validate_multi_gap_supervision.py \
  legged_gym/logs/go2_multi_gap_leap_trajs/teacher_model_22000_temporal_supervision
```

校验器会检查字段完整性，并验证：

```text
Gap_(t-1) + ego_motion_gt_t -> Gap_t
```

输出的 `gap_propagation_mean_error_m` 和
`gap_propagation_max_error_m` 应接近浮点误差量级。

`gap_visible_gt` 当前是基于水平 FOV、深度范围和机器人相对位置的几何可见性，
不表示像素级遮挡。后续训练 Gap Perception 时，可以再结合深度投影误差生成更严格
的像素可见性标签。

## 数据集读取

`RolloutDataset.get_transition_batch()` 现在额外返回：

```python
transition.auxiliary.ego_motion_gt
transition.auxiliary.contact_state_gt
transition.auxiliary.base_height_gt
transition.auxiliary.gap_geometry_gt
transition.next_auxiliary.gap_geometry_gt
```

旧数据集中没有 auxiliary metadata 时，这两个属性均为 `None`，旧训练流程保持兼容。
