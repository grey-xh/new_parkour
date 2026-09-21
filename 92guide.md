# 紧凑双 Gap 视觉时序 Belief Student 方案与验收报告

> 文档日期：2026-09-02  
> 审查对象：当前工作区中的紧凑双 Gap Student、视觉时序 belief、精确双 Gap Teacher、蒸馏与评测代码  
> 结论性质：设计与验收指南，不等同于“当前版本已经最终验收通过”

## 1. 执行摘要

本项目最终要实现的不是一个只会在固定地形上跳两次的策略，而是一个仅依靠机载深度图、机器人本体状态和自身历史，在紧凑连续双 Gap 地形上完成“识别—记忆—起跳—中间平台稳定—再次起跳—最终稳定落地”的可部署 Student 策略。

核心难点是：相机只有 10 Hz、控制器是 50 Hz，并存在 80–142 ms 延迟；Gap2 可能在 Gap1 起跳、机身俯仰或落地冲击期间暂时离开视野；两个 Gap 的间距又很短，容易发生目标身份混淆、旧观测覆盖新观测或把 Gap1 当成 Gap2。视觉时序 belief 的作用，就是把瞬时且不完整的深度观测转成带物理身份、几何位置、可信度和生命周期的连续地形状态，供控制策略在视觉盲区继续决策。

当前代码已经具备较完整的基础框架：双 Gap 专用几何观察器、时序 GRU、机器人运动补偿、Gap 生命周期管理、无复活 tombstone、零初始化残差适配器、Teacher→Student 蒸馏、感知与控制分阶段训练、alpha=0 回退路径、动力学 belief 扩展以及硬件安全约束。但当前工作区缺少若干数据集、Teacher/Student checkpoint，部分任务没有注册，且最新 belief、Gap1 phase adapter、动力学 belief 默认注入系数仍为 0。因此，当前状态应定义为“设计和代码路径基本形成、历史阶段性证据存在，但当前快照尚不能独立复现最终闭环结果，也尚未完成最终验收”。

最可信的论文价值不应表述为“首次提出视觉时序 belief”或“首次用 Teacher–Student 做视觉跑酷”，因为这些宽泛方向已有大量工作。更准确的贡献方向是：

1. 面向紧凑连续 Gap 的显式、对象级、身份保持的地形 belief，而不是只使用不可解释的循环隐变量；
2. 对感知记忆的生命周期、退休与禁止复活建立可测试的不变量；
3. 使用 alpha=0 可精确回退、低权限残差、物理 Gap 身份门控，将新 belief 安全地接入已有控制器；
4. 用同一 checkpoint 的 correct belief、alpha=0、belief shuffle 三臂实验验证 belief 对动作和成功率的因果作用；
5. 将感知正确性、闭环越障、硬件约束和安全连续违规统一为一个验收体系。

这些创新只有在完成可复现、多种子、同轨迹配对消融、视觉破坏测试以及最好包含实机结果后，才能成为有说服力的论文贡献。

---

## 2. 项目范围与最终目标

### 2.1 任务定义

当前紧凑双 Gap 任务的主要条件为：

| 项目 | 当前配置/目标 |
|---|---|
| Gap 数量 | 固定 2 个物理 Gap |
| 单个 Gap 宽度 | 0.30–0.50 m，独立随机 |
| Gap 间平台长度 | 0.30–1.00 m；其中约 70% 为 0.30–0.50 m 紧凑平台 |
| 第一 Gap 前助跑距离 | 约 2.4 m |
| 前向速度命令 | 1.50–1.80 m/s |
| 深度输入 | 48×64，10 Hz |
| 控制频率 | 50 Hz |
| 视觉延迟 | 80–142 ms |
| Student 输入 | 深度图、本体观测、历史状态；部署时不得读取地形真值或特权高度图 |
| Student 输出 | 12 个关节动作 |
| 最终成功 | 依次越过 Gap1、在中间平台形成可控状态、越过 Gap2并稳定落地，同时无持续硬件约束违规 |

这里的“双 Gap”必须指两个独立随机的物理障碍，而不是把一个 Gap 拆成两个虚拟阶段，也不能使用固定 Gap 先验在控制时直接推断 Gap2。

### 2.2 最终交付目标

最终交付物应是一个冻结的 Student checkpoint 及其完整复现实验包，满足以下目标：

- 只使用部署可获得的观测完成紧凑连续双 Gap；
- 在 Gap 暂时不可见、深度帧重复和视觉延迟存在时，仍保持正确的 Gap 身份与几何估计；
- belief 确实参与控制，而不是仅产生好看的辅助预测；
- 对随机地形、随机动力学和不同随机种子具有稳定成功率；
- 在位置、速度、力矩和动作限制下无持续违规；
- alpha=0 时能够严格退回原始策略行为，便于回滚和定位回归；
- 训练、评测、数据划分、checkpoint 和结果表均可从当前仓库复现；
- 如果论文声称可部署，应至少完成 sim-to-sim，并以 Go2 实机结果或清楚标注的实机待办支撑该声称。

### 2.3 不属于最终目标的内容

- 使用仿真地形真值直接辅助部署期 Actor；
- 只验证离线几何预测、不验证闭环动作效果；
- 只在一个种子、一个 checkpoint 或少量手选地形上展示视频；
- 用固定双 Gap 间距、固定 Gap 顺序先验代替视觉感知；
- 把“能输出 belief 向量”当作 belief 已经有效；
- 把 Teacher 的成功率直接当作 Student 的最终成功率。

---

## 3. 当前采用的方案

### 3.1 总体结构

```text
48×64 深度图 ──> Depth CNN/Gap Observer ──> 当前帧 Gap 几何与置信度
                                              │
本体状态历史 ──> Proprio Encoder ──> GRU ─────┼──> 时序几何 belief
                                              │
估计机体运动 ──> 坐标传播/重锚定 ──────────────┤
                                              ↓
                              身份关联 + 确认 + 退休 + 禁止复活
                                              │
             当前深度 latent ──────────────────┼──> 低权限残差适配
                                              ↓
                           Teacher 蒸馏得到的基础 Actor
                                              ↓
                                      12 关节动作
```

系统没有完全用记忆替代当前深度，而是保留原始反应式视觉 latent，再由 belief 通过零初始化、可调 alpha 的残差支路提供增量。这种结构降低了新模块刚接入时破坏已有策略的风险。

### 3.2 显式 Gap 几何

每个物理 Gap 的几何表示围绕以下量构建：

```text
[near_x, near_y, far_x, far_y, width, depth, heading]
```

时序观察器的输出还包含 presence/confidence。内部对 Gap 宽度设置合理边界，并把几何量维护在机器人当前偏航坐标系中。两条 course slot 对应 Gap1 和 Gap2 的物理身份，而不是简单对应“当前图像里左边/右边”或“最近/最远”的瞬时排序。

### 3.3 时序观察器与运动补偿

`TemporalGapGeometryObserver` 使用深度特征历史和本体历史，通过 proprio encoder 与 GRU 形成隐藏状态。当前配置保存 64 个控制步，约等于 1.28 s 的控制历史。由于深度只有 10 Hz，而控制为 50 Hz，所以这不是 64 张独立图像，里面包含大量重复深度帧，但本体状态仍会逐步变化。

机器人自运动补偿使用部署时可获得的运动学估计速度，不依赖仿真真值。两帧之间根据估计位移和偏航变化传播 Gap 几何，使目标暂时进入视野盲区时仍能保持相对位置。

### 3.4 Gap 生命周期与身份管理

当前设计中比较有价值的部分，是把每个 Gap 当作有生命周期的物理对象：

1. 新候选需要连续观测确认，避免单帧噪声直接写入；
2. 已确认目标通过几何关联更新，同时保持 course order；
3. 只有在动态条件安全时才允许重新锚定，防止落地冲击期误覆盖；
4. 目标离开视野后依靠置信度和自运动继续传播；
5. Gap 被越过后进入 retired/tombstone 状态；
6. retired Gap 不允许被后续噪声“复活”；
7. 最终 Gap 可保持到 episode reset，以避免落地阶段身份丢失。

这比“让 GRU 自己记住一切”更容易审计，因为身份交换、重复目标、退休减少和目标复活都可以写成明确测试。

### 3.5 Teacher–Student 与特权信息边界

训练路线使用精确双 Gap privileged Teacher 产生动作监督，Student 通过动作蒸馏和多种辅助损失学习。Teacher 可以使用高度扫描、精确地形和仿真特权状态；Student Actor 的部署路径只能使用相机、本体状态和自己的历史。特权量可以用于：

- Teacher 动作标签；
- Critic；
- Gap 几何、可见性、接触、机体高度、运动、自适应动力学等训练标签；
- 离线评测真值。

特权量不能在部署 forward 路径中成为 Actor 输入，也不能通过“固定先验”“隐藏缓存”“评测脚本注入”绕回控制支路。

### 3.6 Belief 接入控制器

当前策略保留基础 terrain/depth latent，并设置 belief residual adapter：

```text
terrain_latent_final = terrain_latent_base + alpha × residual(belief, context)
```

其关键安全属性包括：

- adapter 零初始化；
- alpha=0 时走硬旁路，应与基础 Actor 输出逐位一致；
- alpha 可以从很小的值开始，例如历史 T5 使用 0.05；
- 可使用目标 course index 和 phase gate，防止 Gap2 belief 在不相关阶段改变动作；
- 当前新增 Gap1 phase adapter 和动力学 belief adapter 也采用默认 alpha=0 的方式接入。

需要特别说明：当前配置中若 alpha 保持为 0，belief 虽然会被估计、记录和评测，但不会影响动作。因此最终验收必须检查实际运行配置和 checkpoint 中的 alpha，而不能只检查网络里存在 belief 模块。

### 3.7 当前可靠性写入机制的真实状态

代码中存在 learned reliability gate，但当前有效配置 `use_reliability_write_gate=False`。在 stale-safe 路径下，当前主要依赖“是否为新深度帧、观测置信度、几何合理性、生命周期状态”等确定性条件决定是否写入 belief。learned gate 更接近辅助监督或可选功能，不能在论文中表述为当前最终策略已使用的核心自适应融合机制。

这不是缺点本身：确定性门控更容易审计，也可能更稳。但论文和实现说明必须一致。若要主张 learned reliability fusion，应重新启用、训练并与硬门控进行独立消融。

### 3.8 动力学 belief

当前代码新增了 17 维动力学 belief，目标包括摩擦、质心三轴偏移、附加质量和 12 个电机强度，并使用独立的历史 GRU 与监督 bottleneck 进行估计。它可能帮助策略适应动力学随机化，但它不是“视觉时序地形 belief”的必要组成部分，也不是宽泛意义上的新概念。Rapid Motor Adaptation 已经系统使用历史交互在线推断环境/动力学因素，[RMA 原论文](https://arxiv.org/abs/2107.04034)可作为直接先例。

建议把地形 belief 与动力学 belief 在实验和论文中拆开：先证明双 Gap 地形记忆本身有效，再单独展示动力学 belief 的增益。否则两个模块同时改变，无法知道成功率来自哪一个，也容易造成论文主线失焦。

---

## 4. 为什么要添加视觉时序 Belief

### 4.1 它解决的不是普通单帧识别问题

紧凑双 Gap 的困难来自部分可观测性：

- 同一深度图会被控制器重复使用约 5 次；
- 图像到达动作时已经有 80–142 ms 延迟；
- Gap2 在接近 Gap1 时可能较远、分辨率低，起跳后又可能进入相机盲区；
- 机身俯仰和落地振动会导致深度变化，即便地形没有变化；
- Gap1 和 Gap2 相距很近，仅依靠“当前最近 Gap”容易交换身份；
- 在中间平台上留给重新观察和重新起跳的时间很短。

单帧策略只能对“现在看到的像素”作反应；时序 belief 则试图估计“世界中仍然存在、但此刻未完整看见的两个 Gap”。

### 4.2 对控制的直接意义

- 提前形成 Gap2 的几何记忆，在越过 Gap1 时为第二次起跳保留信息；
- 在重复帧和短期缺帧期间按机体运动传播地形，而不是把旧图像误当成新世界状态；
- 将 Gap1 与 Gap2 的物理身份固定下来，避免动作阶段错配；
- 让中间平台稳定、Gap2 起跳和最终落地具有可连续跟踪的上下文；
- 把“看到没有”“估计多准”“什么时候应该相信”从不可解释隐变量变成可单独评测的信号；
- 通过低权限残差接入，保留原策略的基本能力和明确回退路径。

### 4.3 科学意义

如果实验设计严谨，该模块可以回答一个比“加 GRU 是否涨点”更有价值的问题：在连续障碍造成的结构化视觉盲区中，显式对象级记忆是否能比瞬时视觉和无身份隐式记忆更可靠地支持闭环运动？

真正的科学证据必须同时满足：

1. belief 离线估计正确；
2. belief 生命周期没有身份错误；
3. correct belief 的闭环表现优于 alpha=0；
4. correct belief 的闭环表现优于时间打乱或跨 episode 打乱的 belief；
5. 提升不能以安全违规、单 Gap 退化或使用 oracle 为代价。

---

## 5. 推荐技术路线

### 阶段 A：冻结任务语义和复现基线

1. 注册精确双 Gap Teacher、Student 和所有评测 task；
2. 固定 terrain、相机、延迟、动力学随机化、安全限制和成功判定；
3. 保存完整 resolved config、Git commit、dirty diff、随机种子和依赖版本；
4. 补齐 Teacher checkpoint、Student checkpoint、轨迹 metadata 和哈希；
5. 先复现 alpha=0 基础策略，确认不因重构发生回归。

这一阶段没有通过前，不应继续比较新模块成功率，因为结果无法归因和复现。

### 阶段 B：训练精确任务 Teacher

Teacher 与 Student 必须面对相同的双 Gap 分布、动力学随机化和硬件限制，只在观测权限上不同。Teacher 训练完成后，需要多随机种子闭环验证，并生成覆盖 Gap 宽度、平台间距、动力学参数和失败边界的蒸馏数据。

当前代码注释提到一个精确双 Gap Teacher 在种子 9101–9103 上取得 65/80 严格成功且无持续限制违规，但本工作区缺少对应 checkpoint 和日志。该数字只能视为待复核的代码注释，不能作为本报告确认的验收结论。

### 阶段 C：训练视觉观察器，不接入动作

先令 `alpha=0`，只训练：

- 单帧 Gap presence、置信度和几何；
- 时序 Gap 几何与 course identity；
- ego motion、contact、base height；
- gap visible/future/valid；
- depth quality、新帧/旧帧、frame age；
- 可选动力学参数估计。

在 held-out 几何划分上通过感知准入门槛后，才允许 belief 影响 Actor。训练集和 held-out 集必须按几何参数或完整 course 划分，不能把相邻帧随机拆到两边造成泄漏。

### 阶段 D：验证时序生命周期

使用真实 rollout 序列而非打乱帧，检查：

- Gap1/Gap2 identity mismatch；
- duplicate course slot；
- retired 状态是否单调；
- retired Gap 是否复活；
- 重复深度帧期间几何传播是否符合自运动方向；
- Gap2 离开视野后的保持率；
- reset 时所有 episode 状态是否正确清空。

阶段 D 的目标是证明它真的是“时间记忆”，而不是独立帧检测结果的平滑平均。

### 阶段 E：低权限接入控制

1. 冻结观察器和基础 Actor；
2. 只训练小型 belief adapter；
3. 从 alpha=0 开始，逐步增加到小值；
4. 先限定 belief 只在 Gap2 或指定 phase 生效；
5. 每次增加权限都运行 alpha=0 bitwise 回退测试与安全检查；
6. 若训练 Gap1 phase adapter，应单独做有/无该 adapter 的消融；
7. 动力学 belief 不与首次地形 belief 接入同时启用。

### 阶段 F：闭环因果实验

同一 checkpoint、同一组地形和动力学种子运行至少三臂：

| 实验臂 | 目的 |
|---|---|
| correct belief | 测试完整系统 |
| alpha=0 | 测试 belief 不影响动作时的基础能力 |
| shuffled belief | 检查提升是否真的依赖正确时间和身份，而不是参数量或正则化 |

建议额外加入：

- no lifecycle：去掉确认/退休/禁止复活；
- no ego propagation：去掉自运动传播；
- anonymous recurrent latent：相同参数量但无显式 Gap slot；
- hard gate vs learned gate；
- terrain belief only vs dynamics belief only vs both。

所有臂应使用成对 episode，报告成功差异、bootstrap 95% 置信区间，并对二元成功使用配对统计检验。只比较不同训练运行的平均值不足以证明因果作用。

### 阶段 G：视觉破坏、sim-to-sim 与实机

当前相机路径主要体现低频、重复帧和延迟，但没有充分证据表明已经覆盖连续遮挡、随机整帧丢失、深度孔洞、量化和噪声。因此需要显式评测：

- clean；
- 额外延迟；
- 1/3/5/10 帧 stale 或 dropout；
- 图像块遮挡；
- 深度孔洞、飞点、量化、裁剪；
- 相机外参小扰动；
- 亮度无关但深度传感器相关的边缘/反射异常；
- 不同 Gap 宽度和平台间距分桶；
- MuJoCo 或其他物理引擎 sim-to-sim；
- Go2 实机，包含相机时间戳、推理耗时和急停策略。

---

## 6. 需要完成的具体工作

### 6.1 工程与复现

- [ ] 将 `go2_compact_two_gap_privileged_teacher_config.py` 对应 task 注册到环境注册表；
- [ ] 明确 Student 最终 task 名称，清理已移除/未注册版本的配置引用；
- [ ] 恢复或重新生成精确 Teacher checkpoint，并记录 SHA256；
- [ ] 恢复 train/held-out metadata、轨迹文件与划分脚本；
- [ ] 恢复 T4、T5、T6 关键 checkpoint 和原始评测 JSON/日志；
- [ ] 建立一条从 Teacher 训练、数据收集、Student 训练到三臂评测的单命令或清晰流水线；
- [ ] 保存完整配置快照，避免只靠 Python 继承后无法知道实际生效值；
- [ ] 安装并固定测试依赖，确保测试可由标准 `pytest` 执行；
- [ ] 给每次最终评测记录 commit、dirty status、GPU、驱动、Isaac Gym/PyTorch 版本。

### 6.2 感知与 belief

- [ ] 区分“历史 padding 有效”与“本控制步是否来了新深度帧”；
- [ ] 给 GRU 显式输入 `depth_is_new`、`frame_age` 或时间差；
- [ ] 校验 64 control-step history 的实际时间覆盖和重复帧比例；
- [ ] 对 Gap 几何输出做校准曲线，而不只计算平均误差；
- [ ] 把 GT visibility 从仅几何视锥标签扩展为近似像素可见/遮挡标签；
- [ ] 验证纵向校准偏置只由训练集估计，不能从 held-out 调参；
- [ ] 对 `final-gap hold until reset` 做消融，检查错误最终身份是否会被永久保留；
- [ ] 明确“belief state”是确定性估计与置信度，不应包装成严格 Bayesian posterior；若要主张概率 belief，需要预测分布并验证校准。

### 6.3 控制与训练

- [ ] 确认最终 checkpoint 中 terrain belief alpha 非零，并在日志中打印；
- [ ] 对 Gap1 phase adapter、Gap2 adapter、动力学 adapter 分别训练和消融；
- [ ] 对 adapter 权限设上限，防止通过增大 alpha 掩盖基础策略问题；
- [ ] 使用 Student 自己访问的观测重跑所有闭环评测；
- [ ] 确保训练时 oracle/固定 Gap prior 关闭，并用自动测试锁定；
- [ ] 检查动作蒸馏数据是否覆盖 Teacher 的失败恢复状态，而非只有成功轨迹；
- [ ] 增加 dataset aggregation 或 on-policy correction，降低纯离线蒸馏的分布偏移；
- [ ] 将成功、跌倒、Gap 接触、中间平台失稳和硬件违规分开记录。

### 6.4 安全和部署

- [ ] 同时记录 position、velocity、torque、action 四类最大连续超限步数；
- [ ] 对任何连续超限达到 5 个控制步的 episode 判定安全失败；
- [ ] 检查速度限制：hip/thigh 28.595 rad/s、calf 14.915 rad/s；
- [ ] 检查力矩投影限制为物理上限的 90%；
- [ ] 在实机增加命令限幅、姿态急停、落地失败保护和日志回放；
- [ ] 验证 50 Hz 全链路推理时延，建议单步推理与预处理总耗时小于 20 ms；
- [ ] 确认 episode reset 同时清空 GRU、Gap slots、retired mask、previous depth 和动力学 hidden state。

---

## 7. 验收标准

验收应分为“项目最低验收”和“论文级强验收”。最低验收用于判断当前工程是否可交付；论文级验收用于支撑泛化和创新结论。

### 7.1 Gate 0：可复现性

必须全部满足：

- 所有 task 能从干净环境注册和启动；
- 配置引用的 dataset、metadata、checkpoint 均存在并有哈希；
- 给定 seed 能生成同一地形参数和评测 episode；
- train/held-out 按 course 几何隔离，无逐帧泄漏；
- 最终命令、配置、commit 和结果文件可追踪；
- 标准测试框架可以执行测试集。

当前状态：**未通过**。工作区缺少多个配置引用的数据和 checkpoint，精确 Teacher task 尚未形成完整可运行注册链。

### 7.2 Gate 1：部署权限

必须全部满足：

- Student Actor 仅输入深度、本体状态和自身历史；
- 关闭 regular/fixed Gap prior；
- 关闭任何部署 oracle、地形高度扫描和真值运动；
- Teacher 特权量只用于训练监督、Critic 或离线评价；
- 在 forward hook 或输入审计中确认不存在隐式真值泄漏。

当前代码方向：固定 Gap prior 和 oracle 路径被明确关闭，但仍需对最终 checkpoint 和评测命令做运行时审计。

### 7.3 Gate 2：Teacher 准入

项目最低建议：

- 精确双 Gap、完整动力学随机化下，多种子总成功率不低于 80%；
- 每个种子不出现明显崩溃；
- 持续硬件约束违规 episode 数为 0；
- Teacher 失败分布有记录，并进入后续数据补采样。

当前只存在“65/80、种子 9101–9103、持续违规为 0”的代码注释，因缺少 artifact 不能视为通过。

### 7.4 Gate 3：T4 感知准入

以下可作为当前项目最低阈值：

| 指标 | 阈值 |
|---|---:|
| Gap1 takeoff near-edge P95 误差 | ≤ 0.20 m |
| Gap2 takeoff near-edge P95 误差 | ≤ 0.20 m |
| Gap1 takeoff far-edge P95 误差 | ≤ 0.20 m |
| Gap2 takeoff far-edge P95 误差 | ≤ 0.20 m |
| 两 Gap course matching | ≥ 80% |
| Gap2 离开视野后的 hold rate | ≥ 95% |
| 重复深度帧时传播方向/单调性 | ≥ 95% |
| identity mismatch | 0 |
| duplicate slot | 0 |
| retired 数量反向减少 | 0 |
| retired Gap resurrection | 0 |

历史提交文档记录过 T4 `model_100` 在 200 条 held-out 轨迹、17,016 帧上的结果：两 Gap near-edge P95 分别为 0.1683 m、0.1692 m，far-edge P95 为 0.1983 m、0.1960 m，matching 100%，Gap2 hold 99.90%，重复帧单调性 99.16%，身份/重复/复活错误均为 0。这个结果说明设计曾达到感知准入水平，但当前工作区缺失相应 checkpoint、数据和日志，因此应标注为“历史证据，待复现”。

### 7.5 Gate 4：alpha=0 回退

- 同一输入、同一 hidden state、eval mode 下，启用模块但 `alpha=0` 与完全绕过模块的动作必须逐位一致；
- rollout 成功率和安全结果不得因仅加载未启用模块而发生变化；
- 测试覆盖 reset、batch 部分 reset、旧帧、新帧和 Gap retirement。

当前单元代码包含 alpha=0 精确性测试。由于环境缺少 `pytest`，本次审查使用轻量方式执行了该测试文件中 49 个零参数测试函数，结果为 49/49 通过；这只能算代码级 smoke test，不替代标准测试和闭环回归。

### 7.6 Gate 5：belief 因果准入

最低要求：

- 使用同一 checkpoint 和完全配对的 episode；
- `correct belief > alpha=0`；
- `correct belief > shuffled belief`；
- 建议 correct belief 相对 alpha=0 至少提升 5 个百分点；
- 95% bootstrap 置信区间下界大于 0，或配对检验达到预先规定显著性；
- T4 感知指标不退化；
- 安全违规不增加。

历史 T5 `model_130` 三种子汇总记录为：correct 134/160（83.75%）、alpha=0 122/160（76.25%）、shuffle 127/160（79.375%），即分别提升 7.5 和 4.375 个百分点。这是积极的因果迹象，但样本量较小，历史记录未给出配对显著性和置信区间，且 artifact 当前缺失，所以不能作为最终论文结论。

### 7.7 Gate 6：最终闭环与安全

当前项目最低标准建议沿用现有实验口径：

- nominal：至少 56/80，即成功率 ≥ 70%；
- 完整随机化：三种子汇总成功率 ≥ 60%；
- 完整随机化每个种子成功率 ≥ 50%；
- position/velocity/torque/action 任一最大连续超限均 < 5 个控制步；
- 持续超限 episode 数为 0；
- correct belief 同时优于 alpha=0 和 shuffle；
- 单 Gap 基准不得出现明显回归；
- 成功必须满足 Gap 顺序、边缘 margin、中间平台/最终落地稳定条件，而不只是机器人 base 的 x 坐标越线。

当前成功语义应至少包含：越 Gap margin 0.05 m、平台边缘 margin 0.05 m、稳定 5 步、落地 base height 0.15–0.80 m、|roll|≤0.60 rad、|pitch|≤0.70 rad、至少 1 足接触，最终落地至少 5 个接触步。正式评测必须复用代码中的统一 predicate，不能在不同脚本中重新发明“成功”。

历史 T6 记录中，`model_265` nominal 为 55/80（68.75%），安全连续违规为 3/2/0/0，没有持续违规；它距离最低目标只差一次成功，但仍然是**未通过**。`model_325` 同样为 55/80，且位置连续超限达到 9 步并出现 1 个持续违规 episode，应明确拒绝。历史记录截至当时没有最终合格 checkpoint。

### 7.8 Gate 7：视觉鲁棒性

项目最低要求应新增一张独立鲁棒性表，至少覆盖 clean、额外延迟、stale/dropout、块遮挡和深度噪声。每种破坏都应报告：

- 总成功率和按 Gap 宽度/平台长度分桶成功率；
- Gap identity 和 resurrection 错误；
- correct/alpha=0 差异；
- 安全连续违规；
- 相对 clean 的性能下降。

建议标准：中等强度视觉破坏下总成功率下降不超过 15 个百分点，且 identity mismatch、duplicate 和 resurrection 仍为 0。具体破坏强度必须在实验前固定，不能看到结果后调整。

当前状态：**无充分证据通过**。现有配置提供低频与延迟，但显式视觉 corruption 覆盖不足。

### 7.9 论文级强验收

为了避免 80 次试验带来的高方差，建议论文主结果至少使用 5 个种子 × 200 个 episode：

- 总成功率 ≥ 80%；
- 每个种子 ≥ 70%；
- 最困难的 Gap 宽度/平台间距分桶 ≥ 65%；
- correct belief 对 alpha=0 和 shuffle 的配对提升具有 95% 置信证据；
- 至少一种跨物理引擎验证；
- 若声称实机可用，报告多轮 Go2 实机成功率、失败类型和安全事件，而非只提供精选视频。

论文级阈值是推荐目标，不应倒写成当前代码已经满足的事实。

---

## 8. 当前方案中不合理或需要改进的地方

### 8.1 “64 帧历史”的命名不准确

当前实际是 64 个控制步历史，其中深度图大约每 5 步更新一次。若文档写成“64 帧视觉历史”，会让读者误以为有 64 张独立图像。更准确的名称是“64-step multimodal history”。

改进：显式传入新帧标记和 frame age；也可以只在新深度帧到达时更新视觉 RNN，在每个控制步用本体运动传播几何。

### 8.2 stale 判断依赖 latent 变化过于脆弱

目前通过深度 latent 是否发生变化判断新帧。相同场景的两张真实新帧可能非常接近，编码器数值噪声也可能让重复帧看似变化。

改进：数据管线直接提供相机时间戳或 frame sequence id；latent change 只作为异常兜底，不能作为最终实机的新帧时钟。

### 8.3 learned reliability gate 与论文叙事可能不一致

当前 learned gate 默认关闭，有效策略主要是确定性门控。若报告仍声称“学习式可靠性融合决定写入”，就是实现与论述不一致。

改进：二选一。要么正式采用可审计的硬门控，并把它作为设计选择；要么重新训练 learned gate，完成 hard/learned/no-gate 消融和失效分析。

### 8.4 没有启用时间重投影

当前 `use_temporal_gap_reprojection=False`，相机运动补偿路径也未启用，主要依靠运动学传播。高速起跳和大俯仰时，简单平面运动传播可能不足。

改进：用相机外参和估计 SE(3) 做显式几何重投影，或至少在大俯仰/腾空状态降低写入权限；同时与简单传播对照，避免为复杂而复杂。

### 8.5 可见性标签不等于真实像素可见

当前 GT visibility 更接近几何视锥和距离判断，不能准确表示 Gap 被机器人身体、地形边缘、深度孔洞或相机裁剪遮挡。

改进：从渲染深度和 Gap mask 计算像素级可见比例，区分“在视锥内”“有足够有效像素”“可可靠测量”三个标签。

### 8.6 final Gap 保持到 reset 是强任务先验

它能防止最终落地时 Gap2 被错误回收，但如果一开始写入了错误 Gap2，该错误也可能一直保留。它也降低了向可变 Gap 数量任务泛化的能力。

改进：增加 landed confidence、越障几何证据和超时条件；用消融说明永久保持对双 Gap 成功和错误记忆各自的影响。

### 8.7 固定两个 slot 的泛化边界很窄

当前方案是优秀的“双 Gap 专用对象记忆”，但不能直接称为通用 multi-gap world model。它利用了 course 恰有两个 Gap 且顺序固定的强结构。

改进：论文中诚实限定范围；若要主张通用性，需要支持可变数量、出生/删除、超过两个 Gap、弯道和分叉，并测试 slot capacity 外的行为。

### 8.8 几何维度与任务复杂度可能不匹配

当前预测 near/far 的二维位置、深度和 heading，但训练地形主要是直线走廊。模型可能只靠 longitudinal distance 和 width 完成任务，横向与 heading 指标即使存在也不代表被控制利用。

改进：加入横向偏移、斜 Gap、相机外参扰动或弯曲路线；通过 feature intervention 检查每个几何维度是否真正影响动作。

### 8.9 “belief”不是严格概率后验

当前主要是确定性几何点估计、presence 和 confidence，没有显式状态转移概率、观测似然或经过校准的不确定性。因此更严谨的术语是“temporal belief state”或“object-centric terrain memory”，而不是“Bayesian belief”。

改进：如果要强调不确定性，应输出均值/方差或粒子/分布，对 NLL、ECE、coverage 和风险敏感控制进行评测。

### 8.10 纵向校准偏置存在调参泄漏风险

固定的 longitudinal offset 可能是合理的传感器系统误差校准，但如果由 held-out 表现选择，就会污染评测。

改进：只在训练集或独立 calibration set 上拟合一次，冻结后再评测 held-out，并报告有/无偏置结果。

### 8.11 动力学 belief 造成主线范围膨胀

地形时序 belief、Gap1 phase residual 和动力学 belief 同时进入最新版本，会把一个清楚的问题变成多个模块共同涨点的问题。

改进：按顺序冻结基线：基础 Actor → 地形 belief → Gap1/Gap2 phase adapter → dynamics belief。每一步都保留独立 checkpoint 和消融表。

### 8.12 数据分布偏移仍可能是主要瓶颈

Teacher 轨迹中的 Student 观测分布与 Student 自己犯错后的状态不同。只做离线动作蒸馏，Student 一旦偏离 Teacher 轨迹就可能快速失败。

改进：使用 DAgger 式数据聚合、失败状态重采样或 Student on-policy rollouts，再由 Teacher 查询动作标签。这个做法本身不是创新，但对最终可靠性很重要。

### 8.13 当前复现链断裂

配置引用的关键 artifact 不在本工作区，任务注册也不完整。这是比模型小幅涨点更优先的问题。

改进：先做 artifact manifest、hash、下载/生成脚本和一键 smoke run；没有可复现链，所有历史数字只能是叙述证据。

---

## 9. 与现有论文相比的意义、价值和创新边界

### 9.1 已有工作覆盖了什么

| 相关工作 | 已有能力 | 对本项目创新表述的限制 |
|---|---|---|
| Miki et al., *Learning robust perceptive locomotion for quadrupedal robots in the wild* | 使用注意力式循环编码器融合本体与外感知，在退化/缺失深度下形成 belief 并完成真实四足运动 | 不能声称“首次给四足机器人加入视觉时序 belief”或“首次对不可靠深度做 belief” ([论文](https://arxiv.org/abs/2201.08117)) |
| Cheng et al., *Extreme Parkour with Legged Robots* | 低频、带抖动和伪影的前视深度端到端控制极限跑酷；也是当前代码路线的重要背景 | 不能声称“首次使用低频深度做四足跑酷”或“首次视觉越 Gap” ([论文](https://arxiv.org/abs/2309.14341)) |
| Zhuang et al., *Robot Parkour Learning* | 多个特权技能 Teacher 通过 DAgger 蒸馏到视觉策略 | Teacher–Student、特权 Teacher、DAgger 和深度视觉蒸馏本身不是创新 ([论文](https://arxiv.org/abs/2309.05665)) |
| Kumar et al., *RMA* | 使用交互历史在线推断环境/动力学因素并适应 | 17 维动力学 belief 和历史适应不能单独作为主要新意 ([论文](https://arxiv.org/abs/2107.04034)) |
| DreamWaQ | 从部分可观测历史中学习显式速度与隐式地形上下文 | “本体历史 + 显式/隐式估计”已存在，不应宽泛宣称首创 ([论文](https://arxiv.org/abs/2301.10602)) |
| PIE | 面向不可靠深度的隐式—显式状态估计和跑酷控制 | 仅靠显式/隐式双分支不足以构成差异 ([论文](https://arxiv.org/abs/2408.13740)) |
| REAL, 2026 preprint | 用视觉与本体历史、时空地形记忆、物理引导 Bayesian estimator 和门控处理盲区，并在 Go2 展示实时运行 | “时序记忆解决跑酷视觉盲区”已经高度重叠；本项目必须突出显式对象身份、生命周期和可审计因果验证，而非泛称 memory ([论文](https://arxiv.org/abs/2603.17653)) |
| *Learning Agile Locomotion on Risky Terrains* | 在危险离散地形上实现敏捷运动，但依赖全局地形/外部定位条件 | 可用于强调纯机载部分可观测设置的不同，但不能忽略其风险地形控制贡献 ([论文](https://arxiv.org/abs/2311.10484)) |

### 9.2 当前最有说服力的创新点

#### 创新 1：面向连续 Gap 的对象级时序 belief

不是只维护一个无语义的 RNN latent，而是为 Gap1/Gap2 建立明确的 course identity、边缘几何、可信度和生命周期。这使系统能够回答“记住的是哪个 Gap”“什么时候被确认”“什么时候退休”“是否发生复活”，也使错误可以被精确分类。

要成立需要：与等参数量匿名循环 latent 比较；证明 identity/lifecycle 带来闭环提升，而不只是可解释性更好。

#### 创新 2：对物理身份的不可逆生命周期约束

两帧确认、course-order 关联、受控重锚、退休 tombstone、禁止复活和最终阶段保持构成一组面向高速连续障碍的结构化不变量。相比纯注意力或隐式记忆，这一设计更可审计，也更适合安全分析。

要成立需要：报告每个不变量的违反次数，并通过去除 lifecycle 的消融证明其必要性。

#### 创新 3：可回滚的低权限 belief 控制接入

基础视觉 latent 始终保留；belief 只通过零初始化小型 adapter 和受限 alpha 改变动作；alpha=0 保证精确回退；course identity 和运动 phase 再限制其作用范围。这是一种实用的安全集成方式。

要成立需要：bitwise 回退测试、不同 alpha 曲线、安全违规曲线，以及 adapter 与直接拼接 belief 的对照。

#### 创新 4：从感知准入到闭环因果准入的验证协议

先用 takeoff 时刻 P95 边缘误差、Gap2 hold、重复帧传播和身份不变量验证感知；再用同 checkpoint 的 correct、alpha=0、shuffle 三臂测试 belief 的控制因果作用。这比只报告辅助 loss 或最终成功率更能说明模块为何有效。

要成立需要：使用配对 episode、足够样本和置信区间，并公开评测脚本和原始结果。

#### 创新 5：紧凑双 Gap 下感知—控制—安全联合验收

Gap2 必须在 Gap1 的动作扰动和短平台恢复期中保持，且最终成功同时受稳定落地与连续硬件限制约束。它把感知记忆的正确性和机器人可执行性连接起来。

要成立需要：不能只在简化动力学或软约束环境中评测；还要按平台长度和 Gap 宽度报告最坏分桶。

### 9.3 不建议声称为创新的内容

- GRU、CNN、Teacher–Student、动作蒸馏；
- 使用特权高度图训练视觉策略；
- 低频或延迟深度输入；
- 从历史估计速度、接触或动力学参数；
- 可靠性门控这一宽泛概念；
- 四足机器人视觉跑酷或越 Gap 本身；
- 仅仅增加一个 17 维 dynamics latent；
- 仅仅做 correct/zero/shuffle 三个实验而没有配对统计。

### 9.4 与 REAL 等最新工作的差异化建议

REAL 已经直接覆盖时空地形记忆、视觉盲区、物理引导估计、门控和 Go2 部署，因此本项目若只写“加入 temporal belief 提高盲区鲁棒性”，新颖性不足。建议将论文主问题收紧为：

> 在紧凑连续离散障碍中，显式保持物理对象身份和不可逆生命周期的地形 belief，能否比瞬时视觉及匿名时序 latent 更安全、更可验证地改善闭环越障？

建议核心对照：

1. reactive depth policy；
2. generic GRU/Mamba latent memory；
3. 本项目 object-centric lifecycle belief；
4. 本项目去掉 identity/lifecycle；
5. correct/zero/shuffle；
6. clean/occlusion/stale/latency。

这样，创新不依赖网络骨干是否更新，而落在任务结构、显式状态、生命周期约束和验证方法上。

---

## 10. 当前证据分级

为了避免报告误导，所有结论应按以下等级标注：

| 证据等级 | 含义 | 当前示例 |
|---|---|---|
| A：当前可复现 | 当前代码、数据、checkpoint 和命令齐全，可重新运行 | 相关 Python 文件可解析；49 个零参数单测函数 smoke 通过 |
| B：历史 artifact 记录 | Git 历史文档中有明确数字，但当前本地 artifact 缺失 | T4 `model_100`、T5 `model_130`、T6 `model_265/325` 结果 |
| C：代码注释/设计意图 | 有配置或注释，但没有本地可核验实验 | Teacher 65/80；新 Gap1 adapter；17 维 dynamics belief |
| D：建议目标 | 本报告提出的后续标准，不代表已完成 | 5×200 论文级评测、视觉 corruption、实机验收 |

任何论文表格和项目汇报都不应把 B/C/D 级内容写成 A 级完成项。

---

## 11. 建议的最终实验表

### 11.1 主结果

| 方法 | 输入 | 时序记忆 | 显式身份 | 生命周期 | 成功率 | 持续违规 | 单步耗时 |
|---|---|---|---|---|---:|---:|---:|
| Teacher | 特权 | 可选 | GT | GT |  |  |  |
| Reactive Student | 深度+本体 | 否 | 否 | 否 |  |  |  |
| Generic recurrent Student | 深度+本体历史 | 是 | 否 | 否 |  |  |  |
| Ours alpha=0 | 深度+本体历史 | 估计但不控制 | 是 | 是 |  |  |  |
| Ours shuffled belief | 同上 | 错误时间/身份 | 是 | 是 |  |  |  |
| Ours correct belief | 同上 | 是 | 是 | 是 |  |  |  |

### 11.2 感知与身份

| 方法 | G1 near P95 | G2 near P95 | G1 far P95 | G2 far P95 | hold | mismatch | duplicate | resurrection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 单帧 observer |  |  |  |  |  |  |  |  |
| generic temporal |  |  |  |  |  |  |  |  |
| object lifecycle belief |  |  |  |  |  |  |  |  |

### 11.3 关键消融

| 消融 | nominal | full random | 最短平台 | 最大 Gap | stale-5 | identity error | 安全违规 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 完整方案 |  |  |  |  |  |  |  |
| 无 ego propagation |  |  |  |  |  |  |  |
| 无 lifecycle |  |  |  |  |  |  |  |
| 无 course identity |  |  |  |  |  |  |  |
| hard gate |  |  |  |  |  |  |  |
| learned gate |  |  |  |  |  |  |  |
| 无 terrain belief |  |  |  |  |  |  |  |
| 无 dynamics belief |  |  |  |  |  |  |  |

### 11.4 失败分类

每个失败 episode 至少归类为：

- Gap1 近沿踩入；
- Gap1 远沿碰撞；
- 中间平台过冲；
- 中间平台失稳；
- Gap2 识别/身份错误；
- Gap2 起跳时机错误；
- 最终落地姿态失败；
- 视觉 stale/occlusion 失败；
- 动力学失配；
- 位置/速度/力矩/动作持续违规；
- reset 或 hidden-state 污染。

只给总成功率会掩盖 belief 到底解决了哪一类错误。

---

## 12. 推荐实施优先级

### P0：先恢复可复现性

1. 补齐任务注册；
2. 补齐 Teacher、T4、T5、T6 checkpoint 和 metadata；
3. 固定依赖并运行标准测试；
4. 一键复现 alpha=0 baseline 和历史 T4/T5 指标。

### P1：完成一个最小、清晰的地形 belief 结论

1. 冻结 dynamics belief；
2. 只训练 terrain belief adapter；
3. 做 correct/alpha=0/shuffle 配对三臂；
4. 跑 nominal、full random、单 Gap 回归和安全表；
5. 达到至少 56/80 nominal 后再扩展。

### P2：补足论文所需对照

1. generic recurrent latent baseline；
2. 去 lifecycle/identity/ego propagation；
3. hard gate vs learned gate；
4. 视觉破坏套件；
5. 5×200 强评测与置信区间。

### P3：扩展与部署

1. 单独加入 dynamics belief；
2. sim-to-sim；
3. 时间戳驱动的新帧机制；
4. 实机推理、安全保护和多轮统计；
5. 若需要更强泛化，再扩展到可变数量 Gap、斜 Gap 和弯道。

---

## 13. 最终验收清单

只有下列项目全部勾选，才建议把系统标记为“最终实现完成”：

- [ ] 当前仓库可以从零启动指定双 Gap Teacher 和 Student task；
- [ ] 所有 artifact 有固定地址、版本和哈希；
- [ ] Teacher 在精确目标域通过多种子成功率与安全门槛；
- [ ] T4 held-out 感知、hold 和生命周期不变量全部通过；
- [ ] alpha=0 bitwise 回退及闭环回归通过；
- [ ] 最终运行配置中 belief alpha 明确非零；
- [ ] correct belief 在配对实验中显著优于 alpha=0 和 shuffle；
- [ ] nominal ≥70%，完整随机化汇总 ≥60%，各种子 ≥50%；
- [ ] 最大连续 position/velocity/torque/action 超限均 <5 步；
- [ ] 持续违规 episode 为 0；
- [ ] 单 Gap 能力没有明显回归；
- [ ] 视觉 stale、dropout、遮挡和噪声测试通过；
- [ ] 结果按 Gap 宽度和平台长度分桶，不隐藏最坏情况；
- [ ] Student Actor 没有任何 oracle 或固定 Gap prior；
- [ ] sim-to-sim 通过；
- [ ] 若声称可实机部署，Go2 实机统计、安全机制和全链路时延通过；
- [ ] 论文创新表述限定为对象级身份、生命周期、可回滚接入和因果验收，不夸大为首个时序 belief。

---

## 14. 最终判断

这个方向是有意义的。紧凑双 Gap 将视觉感知、短时记忆、物理身份保持和高速控制紧密耦合，比单 Gap 或连续平整地形更能暴露“看到过但现在看不到”的部分可观测问题。当前方案最有价值的部分不是 GRU 本身，而是将 Gap 变成具有 course identity 和不可逆生命周期的显式对象，并通过低权限 adapter 和三臂干预实验尝试证明它对闭环控制的真实作用。

但当前仍不能宣布最终完成：历史 T4/T5 给出了良好迹象，T6 最好记录仍低于 70% 最低线；当前工作区又缺关键 artifact，最新新增模块默认不影响动作，视觉 corruption、配对统计、跨引擎和实机证据仍不足。正确的下一步不是继续堆模块，而是先恢复可复现链，冻结一个最小地形 belief 版本，用严格的 correct/zero/shuffle、生命周期消融和安全指标拿到一个可信的最终 checkpoint。

如果完成上述工作，本项目相对于现有论文的核心价值可以概括为：**把连续障碍中的视觉记忆从不可解释的时序 latent，提升为具有物理身份、生命周期不变量、可回滚控制权限和可做因果审计的对象级地形 belief，并在紧凑双 Gap 的高风险闭环任务中验证其价值。**

## 15. 主要代码入口

- `legged_gym/legged_gym/envs/go2/go2_compact_two_gap_student_config.py`
- `legged_gym/legged_gym/envs/go2/go2_compact_two_gap_ttbe_config.py`
- `legged_gym/legged_gym/envs/go2/go2_compact_multi_gap_ttbe_config.py`
- `legged_gym/legged_gym/envs/go2/go2_compact_two_gap_privileged_teacher_config.py`
- `legged_gym/legged_gym/utils/terrain/compact_multi_gap_track.py`
- `rsl_rl/rsl_rl/modules/multi_gap_student.py`
- `rsl_rl/rsl_rl/modules/temporal_gap_observer.py`
- `rsl_rl/rsl_rl/algorithms/multi_gap_distillation.py`
- `legged_gym/legged_gym/scripts/evaluate_t4_belief.py`
- `rsl_rl/tests/test_multi_gap_student.py`

