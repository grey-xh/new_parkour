明白，我不应把“训练配置里 `sequence_count=3`”等同于“策略只能跳 3 个 Gap”。你的 Teacher 使用局部特权高度图和循环控制结构，Gap 数量可以通过地形配置调整；只要它在目标双 Gap 分布上通过评测，就可以直接作为双 Gap Student 的 Teacher，不必因为目录名含 `3G` 就重新训练。注释 1

关键判断是：

**需要先训练一个能执行 leap 动作的视觉 Student 控制骨干，但不需要先训练一个独立的单 Gap Student。**

最稳妥的路线是：

```text
多 Gap Teacher
      ↓
目标双 Gap 环境验证
      ↓
Reactive视觉Student（深度+本体+普通GRU）
      ↓ alpha=0 无损迁移
TTBE感知训练（不影响动作）
      ↓ 感知验收
小权限Belief Adapter
      ↓
DAgger/PPO闭环修正
      ↓
correct / alpha=0 / shuffle验收
```

## 1. 先验证 Teacher，而不是立即蒸馏

把双 Gap 地形设置成最终目标分布：

- 物理 Gap 数量：2
- 宽度：0.30–0.50 m
- 中间平台：0.30–1.00 m，并提高 0.30–0.50 m 短平台比例
- 速度：1.50–1.80 m/s
- 完整摩擦、质量、COM、电机强度随机化
- 最终成功必须包括 Gap2 后稳定落地，而不只是越过最终边缘

你的 checkpoint 是有效的 `iter=23400` checkpoint，SHA256 为：

```text
db3f57411c5ff36364cf07e0c0d490caee74953d6c5a8cd83dcaf7e1bc186e63
```

先跑至少 3 个种子、每个 80 个 episode。建议 Teacher 准入条件：

- 总成功率 ≥80%
- 每个种子不能明显崩溃
- Gap1、Gap2 均按顺序越过
- 最终落地稳定
- 持续位置、速度、力矩、动作违规 episode 为 0

如果它直接通过，就用该 checkpoint 收集双 Gap 数据；如果主要失败在 Gap2 后稳定落地，再在双 Gap 环境中做少量 PPO 微调，而不是从头训练 Teacher。

## 2. 先训练 Reactive Student，但直接训练双 Gap

这里的 Reactive Student 是：

- 输入：深度图、本体状态、历史状态
- 不输入：高度扫描、Gap 真值、地形参数、Teacher hidden state
- 网络：Depth CNN + proprio estimator + actor GRU + action head
- 暂时没有显式 Gap1/Gap2 slot 和 belief adapter

仓库已经有对应基线：[go2_compact_reactive_student_config.py](/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/legged_gym/envs/go2/go2_compact_reactive_student_config.py:22)。

这样做的目的不是让它完美解决视觉盲区，而是先把以下能力迁移下来：

- 基本助跑和起跳动作；
- Gap1 越过；
- 中间平台身体控制；
- 基于可见深度调整起跳距离；
- 基本的 Gap2 越过能力；
- 正常落地动作模式。

不要先用单 Gap 训练很久，再切到双 Gap。那样容易让 Actor 学成“看到最近 Gap 就执行一次固定 leap”，中间平台和第二次起跳仍然需要重新学习。

只有当直接蒸馏双 Gap 完全学不起来时，才使用课程：

```text
单 Gap初始化 → 宽间距双 Gap → 紧凑双 Gap
```

而不是把单 Gap 作为必须阶段。

## 3. 数据必须来自目标双 Gap分布

数据中要同时保存：

- Student 深度图；
- Student 本体观测；
- Teacher 动作标签；
- episode reset/done；
- 图像采集时间、到达时间或 frame age；
- `depth_is_new`；
- Gap1/Gap2 near/far edge；
- course identity；
- visibility；
- robot ego-motion；
- 接触和 base height；
- Gap retired/passed 标签。

特权信息只能作为损失标签和评测真值，不能拼进 Student Actor 输入。

尤其不要只保存 Teacher 成功轨迹。还应覆盖：

- Gap1 踩边；
- 中间平台过冲或失稳；
- Gap2 暂时不可见；
- 深度帧重复；
- 落地冲击；
- Student 偏离 Teacher 状态分布后的恢复状态。

训练集和 held-out 集应按完整地形/course 参数划分，不能随机拆相邻帧，否则会发生严重时序数据泄漏。

## 4. 先离线蒸馏，再做 DAgger

第一轮用 Teacher rollout 做离线行为克隆：

\[
L_{\text{action}} =
\lVert a_{\text{student}}-a_{\text{teacher}}\rVert_1
\]

这里建议 L1，因为对少量 Teacher 极端动作更稳。

Reactive Student 达到以下程度后即可进入 TTBE，不要求它已经完全解决双 Gap：

- Gap1 成功率已经较高；
- 能形成合理的起跳和落地动作；
- 双 Gap nominal 有稳定但不完美的成功率；
- 失败主要集中在 Gap2 失明、身份错误或第二次起跳时机，而不是根本不会 leap。

如果 Reactive Student 连 Gap1 都不稳定，先继续动作蒸馏和 DAgger；此时加入 TTBE 通常只会让问题更难定位。

离线训练后一定要用 Student 自己驱动环境，再由 Teacher 对 Student 到达的状态打标签。建议 DAgger 的 Teacher 控制概率逐步降低：

```text
0.20 → 0.10 → 0.05 → 0.00
```

最终阶段必须主要覆盖纯 Student 状态分布。

## 5. 再将 Reactive Student 无损迁移到 TTBE

仓库已经提供迁移入口：

```bash
--initialize_reactive_checkpoint <reactive_student.pt>
```

它会把以下控制主干精确复制进 `TemporalBeliefLeapPolicy`：

- 深度编码器；
- proprio estimator；
- actor GRU；
- action MLP。

同时新建 TTBE 模块，并强制：

```text
belief_fusion_alpha = 0
```

这一步完成后必须验证：

```text
相同观测 + 相同hidden state
Reactive动作 == TTBE alpha=0动作
```

最好是逐位一致，而不只是数值接近。这样以后 TTBE 训练失败时，可以立即回退到已有 Reactive Student。

## 6. 先训练 TTBE 感知，不允许它影响动作

使用：

```bash
--train_temporal_belief
```

此阶段保持：

```text
belief_fusion_alpha = 0
```

冻结：

- 基础深度控制 latent；
- actor GRU；
- action MLP；
- belief adapter。

只训练：

- 深度 Gap observer；
- `TemporalGapGeometryObserver`；
- ego-motion head；
- contact/base-height head；
- depth quality/new-frame 模块；
- identity、confidence 和 lifecycle 相关模块。

核心规则应是：

```text
50 Hz：利用本体运动传播已有 belief
10 Hz：只有新深度帧到达时才允许视觉写入
```

重复使用的旧深度帧绝不能再次被当成新观测覆盖 belief。

延迟监督也必须对齐。机器人速度为 1.5–1.8 m/s，80–142 ms 延迟对应约 0.12–0.26 m 位移。如果直接拿“图像到达时的 Gap 真值”监督旧图像，误差已经可能超过 0.20 m。

正确方式是：

1. 用图像采集时刻的机器人位姿生成 capture-time Gap 标签；
2. 从采集时刻到当前控制时刻，用 Student 可获得的 ego-motion 传播；
3. 最终 belief 表示当前机器人坐标系中的 Gap 几何。

## 7. TTBE 感知通过后，才训练控制 Adapter

建议最低感知门槛：

- Gap1/Gap2 near-edge P95 ≤0.20 m
- Gap1/Gap2 far-edge P95 ≤0.20 m
- course identity matching ≥80%
- Gap2 离开视野后的 hold rate ≥95%
- stale 帧传播正确率 ≥95%
- identity swap = 0
- duplicate slot = 0
- retired Gap resurrection = 0

通过后冻结 TTBE observer 和基础 Actor，只训练小型 `belief_adapter`。

先只让 Gap2 belief 影响控制：

```text
belief_target_course_index = 1
```

alpha 建议渐进：

```text
0.01 → 0.02 → 0.05
```

不要一开始设大 alpha，也不要同时训练：

- Gap1 adapter；
- Gap2 adapter；
- dynamics belief；
- 整个 Actor。

否则即使成功率提高，也无法判断真正贡献来自哪里。

Gap1 仍然失败时，优先修复 Reactive Student 和 DAgger 数据；确认主干足够可靠后，再单独实验 Gap1 phase adapter。

## 8. 最终必须做三臂配对实验

使用同一个 checkpoint、相同地形和动力学种子：

| 实验 | 作用 |
|---|---|
| correct belief | 完整 TTBE |
| alpha=0 | 基础 Reactive 控制能力 |
| shuffled belief | 检查是否真正依赖正确身份和时序 |

可靠 TTBE 应满足：

```text
correct > alpha=0
correct > shuffled
```

建议 correct 相对 alpha=0 至少提升 5 个百分点，同时：

- 感知指标不能退化；
- 单 Gap 能力不能明显下降；
- 安全违规不能增加；
- 最短平台、最大 Gap 分桶仍需有效。

最后再测试：

- stale 1/3/5/10 帧；
- 整帧 dropout；
- Gap2 遮挡；
- 深度孔洞和飞点；
- 相机外参扰动；
- 额外视觉延迟；
- 完整动力学随机化。

一句话总结：**先直接蒸馏一个同分布的紧凑双 Gap Reactive Student，让它掌握基本 leap 控制；然后 alpha=0 接入并单独训练 TTBE 感知；感知通过后只给 Gap2 belief 小幅、门控的残差控制权限；最后用 DAgger/PPO 和 correct/zero/shuffle 配对实验完成闭环验收。**