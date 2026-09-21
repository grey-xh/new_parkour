# Go2 Multi-Gap Leap Teacher

任务名：`go2_multi_gap_leap_teacher`。

该任务继承原 `go2_leap` Teacher 的 279 维观测、网络、PPO、奖励和机器人控制，
只将地形替换为：

- 连续 3 个 Gap；
- 每个 Gap 独立随机宽度 `0.3--0.8 m`；
- 前一 Gap 远沿到后一 Gap 近沿固定 `1.0 m`；
- 最后一个 Gap 后带平坦落地区块。

默认从以下检查点严格恢复模型权重：

```text
legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt
```

## 微调

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_multi_gap_leap_teacher \
  --headless \
  --num_envs 512 \
  --max_iterations 10000
```

`max_iterations` 是从 checkpoint iteration 22000 开始追加的训练次数。默认使用
新的 AdamW optimizer、`5e-5` 学习率，不恢复旧 optimizer state。日志输出到：

```text
legged_gym/logs/multi_gap_leap_teacher_go2/
```

显存不足时可先使用 `--num_envs 128` 或 `--num_envs 256`。

## 正式评测

将 `<new_checkpoint>` 替换为微调生成的模型：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_multi_gap_leap_teacher \
  --checkpoint_path <new_checkpoint> \
  --headless \
  --num_envs 32 \
  --num_gaps 3 \
  --episodes 300 \
  --episode_length 12 \
  --nominal \
  --min_teacher_success 0.8
```

只有新布局评测通过教师门槛后，才应使用该 checkpoint 采集学生蒸馏轨迹。
