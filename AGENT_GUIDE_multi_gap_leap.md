# AGENT_GUIDE.md
# 连续多 Gap 四足机器人视觉鲁棒运动控制方案 —— Agent 理解手册

> 目的：本文件不是立即要求你修改代码，而是先让你完整理解本项目的研究目标、技术路线、模块职责、数据流和实现边界。  
> 在开始编码前，请先阅读并建立对整个系统的统一认识。后续具体实现任务将逐步下发。

---

## 1. 项目背景

本项目面向 Unitree Go2 四足机器人在连续沟壑（multi-gap）环境中的自主跨越（leap）任务。

当前已经训练完成一个 **Teacher Policy（教师策略）**。Teacher 在仿真环境中可以访问真实地形、真实机器人状态以及其他 privileged information，因此能够稳定执行 leap。

接下来的目标不是重新训练 Teacher，而是构建一个可以部署到真实机器人上的 **Student Policy（学生策略）**。

Student 不能依赖仿真中的上帝视角信息，而只能依赖：

- 深度相机；
- 机器人本体感知；
- 历史地形记忆；
- 由本体历史估计出的机器人自运动；
- 视觉可靠性估计。

最终通过 Teacher–Student / DAgger 完成策略蒸馏。

---

# 2. 要解决的核心问题

连续 Gap 场景与单个 Gap 不同。

机器人在跨越第一个 Gap 时会发生：

- 机身快速 pitch；
- 高角速度；
- 竖直方向快速运动；
- 相机视角剧烈变化；
- 深度图空洞；
- 无效像素增加；
- 部分帧严重退化；
- 短时间内完全无法可靠观察前方地形。

但是在起跳之前，机器人可能已经通过深度相机看到了：

- Gap 1；
- Gap 2；


如果策略只依赖当前深度图：

```text
Depth_t -> Policy
```

那么一旦 `Depth_t` 暂时失效，机器人就可能“忘记”之前已经看到的 Gap 2 。

本项目真正要解决的问题是：

> 在当前深度视觉短时退化甚至暂时失效时，仍然维持机器人对前方多个 Gap 相对位置的连续认知。

---

# 3. 项目的核心思想

本项目不要求每一帧视觉都可靠。

而是建立一个：

## Reliability-Aware Temporal Terrain Belief

即：

**可靠性感知的时序地形状态 / 地形记忆框架**

基本思想为：

```text
当前深度视觉
      |
      v
Multi-Gap Perception
      |
      +----------------------+
      |                      |
      v                      |
Visual Reliability           |
      |                      |
      |                Historical Terrain Memory
      |                      |
      |                Ego-motion Propagation
      |                      ^
      |                      |
      +----------+-----------+
                 |
                 v
        Reliability-aware Fusion
                 |
                 v
            Terrain Belief
                 |
          + Proprioception
                 |
                 v
           Student Policy
                 |
                 v
              Action
```

---

# 4. 一句话描述整个方案

深度视觉负责发现前方多个 Gap；

历史地形记忆保存最近可靠视觉观测得到的 Gap 信息；

状态估计模块利用本体感知历史估计机器人自身运动；

当视觉暂时退化时，根据机器人自身运动将历史 Gap 的位置传播到当前机器人坐标系；

视觉可靠性门控根据当前深度图质量和机器人动态状态，在当前视觉结果和传播后的历史地形记忆之间进行自适应融合；

最终形成连续的 Terrain Belief，供 Student Policy 决策使用。

---

# 5. 系统的核心数据流

系统在时间步 `t` 的主要数据流如下。

## 5.1 当前视觉

输入：

```text
D_t = current depth image
```

经过视觉感知模块：

```text
G_visual_t = VisualPerception(D_t)
```

`G_visual_t` 描述当前视觉检测到的多个 Gap。

---

## 5.2 本体感知历史

输入历史窗口：

```text
H_t = [
    O_prop(t-k),
    ...,
    O_prop(t-1),
    O_prop(t)
]
```

其中 `O_prop` 可包含：

- base angular velocity；
- roll / pitch；
- joint positions；
- joint velocities；
- previous actions；
- foot contact states；
- IMU information；
- 其他已有 proprioceptive states。

经过自运动估计器：

```text
delta_pose_t, motion_uncertainty_t
    = EgoMotionEstimator(H_t)
```

---

## 5.3 历史地形传播

上一时刻已有：

```text
M_(t-1)
```

其中保存最近可靠视觉观测得到的 Gap 信息。

利用：

```text
delta_pose_t
```

将上一时刻的地形记忆变换到当前机器人坐标系：

```text
M_pred_t = Propagate(
    M_(t-1),
    delta_pose_t
)
```

即：

```text
历史地形 + 机器人运动
        ->
当前时刻预测地形
```

---

## 5.4 视觉可靠性

视觉可靠性模块估计：

```text
c_visual_t ∈ [0, 1]
```

高置信度：

```text
c_visual_t -> 1
```

说明当前视觉可靠。

低置信度：

```text
c_visual_t -> 0
```

说明当前视觉不可靠，应更多依赖历史传播结果。

可靠性可以考虑：

### 深度图质量

- valid depth ratio；
- hole ratio；
- invalid pixel ratio；
- depth discontinuity；
- frame-to-frame consistency；
- obstacle feature consistency。

### 机器人动态状态

- base angular velocity；
- pitch；
- roll；
- acceleration；
- leap phase；
- contact / flight state。

---

## 5.5 视觉与记忆融合

最终地形状态：

```text
TerrainBelief_t
    = Fuse(
        G_visual_t,
        M_pred_t,
        c_visual_t,
        motion_uncertainty_t
      )
```

最简单可以理解为：

```text
TerrainBelief
=
visual_confidence * current_visual
+
(1 - visual_confidence) * propagated_memory
```

但后续实现可以采用 learnable gating，而不是固定公式。

---

# 6. Gap 的表示

不要只用“Gap 距离”表示一个沟壑。

建议每个 Gap 至少描述：

```text
Gap_i = [
    near_edge_distance,
    far_edge_distance,
    width,
    relative_heading,
    confidence
]
```

如果当前仿真任务主要是一维正前方连续沟壑，可先简化：

```text
Gap_i = [
    near_edge_distance,
    width,
    confidence
]
```

最多维护固定数量的未来 Gap，例如：

```text
Gap_1
Gap_2

```

其中：

- `Gap_1`：当前最近的待跨越 Gap；
- `Gap_2`：第二个 Gap；


---

# 7. Terrain Memory 的定义

Terrain Memory 不是机器人历史状态。

它保存的是：

> 机器人之前通过可靠视觉已经观测到的环境信息。

例如：

```text
M_t = [
    Gap_1,
    Gap_2,

]
```

每个 Gap 都需要带：

```text
confidence
```

历史记忆需要满足三个基本规则。

---

## 7.1 写入

只有当当前视觉足够可靠时，才更新 / 校正历史记忆。

---

## 7.2 传播

视觉不可靠时：

```text
M_(t-1)
    ->
ego-motion propagation
    ->
M_pred_t
```

---

## 7.3 遗忘

Memory 不能永久保存。

至少要支持：

- Gap 已被机器人跨过后删除；
- 长时间未被视觉重新确认，confidence 衰减；
- confidence 低于阈值后失效；
- 新的可靠视觉观测可以重新校正 memory。

---

# 8. Ego-Motion Estimator 的职责

这个模块的职责不是直接预测 Gap。

它只负责估计：

> 从上一时刻到当前时刻，机器人自己运动了多少。

即：

```text
Proprioception History
        ->
Robot Ego-motion
```

再通过坐标变换：

```text
Robot Ego-motion
        ->
Terrain Memory Propagation
```

推荐输出：

```text
delta_x
delta_y
delta_z
delta_yaw
```

根据场景需要也可以包含：

```text
delta_roll
delta_pitch
```

同时建议输出：

```text
motion_uncertainty
```

后续还可以增加：

```text
motion_phase
```

例如：

```text
approach
takeoff
flight
landing
```

特别注意：

飞行阶段没有稳定足端接触，因此自运动估计通常更困难，不能默认所有阶段的估计置信度相同。

---

# 9. Visual Reliability Gate 的职责

Visual Reliability Gate 不是控制器。

它只负责回答：

> 当前这帧视觉值得相信多少？

输出：

```text
c_visual ∈ [0,1]
```

不能简单地把视觉判断设计成硬开关：

```text
good / bad
```

优先采用：

```text
soft confidence
```

并建议考虑 hysteresis 或 temporal smoothing，避免视觉权重在连续帧之间剧烈跳动。

---

# 10. Student Policy 的观测

最终 Student 不能使用 Teacher 的 privileged terrain。

推荐 Student 输入概念上为：

```text
O_student = [
    proprioception,
    terrain_belief
]
```

其中：

```text
terrain_belief
```

已经融合：

- 当前深度视觉；
- 历史地形记忆；
- ego-motion propagation；
- visual reliability。

如果工程上需要，也可以保留：

```text
visual_feature
memory_feature
visual_confidence
```

作为独立输入。

但设计原则是：

> Policy 不应该承担“视觉是否可靠、历史 Gap 现在在哪里”这些底层感知逻辑。

这些任务尽量由前面的 perception / memory 系统完成。

---

# 11. Teacher Policy 的角色

Teacher 已经训练完成。

Teacher 应保持冻结：

```text
teacher.eval()
requires_grad = False
```

Teacher 使用 privileged observation：

```text
O_teacher
```

并输出：

```text
a_teacher
```

Teacher 的主要作用是：

1. 提供专家动作；
2. 为 Student 提供 DAgger supervision；
3. 在 Student 因视觉退化进入异常状态时，仍然提供正确专家动作。

不要在后续阶段随意修改 Teacher 的输入定义或策略结构，除非明确要求。

---

# 12. DAgger 在本项目中的位置

本项目最终采用：

```text
Teacher -> Student
```

的 DAgger 蒸馏。

核心过程：

```text
Student rollout
      |
      v
Student reaches state s_t
      |
      +------ Teacher sees privileged state
      |              |
      |              v
      |         a_teacher
      |
      v
O_student_t
      |
      +----> save (O_student_t, a_teacher)
```

然后训练：

```text
Student(O_student_t)
    ≈
a_teacher
```

主要动作蒸馏损失：

```text
L_action =
|| a_student - a_teacher ||^2
```

DAgger 的关键点：

**状态由 Student 实际访问，动作标签由 Teacher 提供。**

---

# 13. 为什么本项目需要 DAgger

普通 Behavior Cloning 只在 Teacher 轨迹上训练。

但本项目中 Student 会因为：

- visual dropout；
- terrain memory error；
- ego-motion error；
- gating error；
- action approximation error；

进入 Teacher 原本不会访问的状态。

所以必须让 Student 自己 rollout，然后 Teacher 在这些状态上重新给出动作标签。

特别是连续多 Gap：

```text
Gap1 -> Gap2 -> Gap3
```

误差会逐步积累，因此 DAgger 比单纯 BC 更适合。

---

# 14. Visual Failure Training

Student 训练过程中必须主动加入视觉退化。

本项目研究重点不是正常视觉条件，而是：

> intermittent visual degradation

即短时间视觉退化。

需要模拟的情况包括：

```text
random pixel dropout
block dropout
depth holes
invalid depth
depth noise
frame freeze
frame delay
short consecutive frame loss
```

尤其需要加入：

```text
N-frame visual dropout
```

例如测试：

```text
0
2
4
6
8
10
```

连续视觉失效帧。

目标不是要求视觉网络在所有坏图情况下仍识别正确，而是验证：

> 当视觉不可靠时，Terrain Memory 是否能够维持地形认知。

---

# 15. 推荐的后续开发顺序

Teacher 训练完成后，因此后续代码开发按照以下顺序进行。

## Phase A — 数据接口

实现仿真数据采集，包括：

```text
depth
proprioception
ground-truth robot pose
ground-truth gap geometry
teacher observation
teacher action
```

---

## Phase B — Multi-Gap Visual Perception

实现：

```text
Depth
 ->
Gap Geometry
```

先独立验证视觉能否识别多个 Gap。

---

## Phase C — Terrain Memory

建立：

```text
GapMemory
TerrainMemory
```

数据结构及：

```text
insert
update
remove
confidence decay
```

机制。

---

## Phase D — Ego-Motion Estimator

实现：

```text
Proprio History
 ->
delta pose
 +
uncertainty
```

使用 simulation ground truth pose 监督训练。

---

## Phase E — Memory Propagation

实现：

```text
TerrainMemory_(t-1)
+
delta_pose
 ->
PredictedTerrainMemory_t
```

重点验证传播误差。

---

## Phase F — Reliability Gate

实现：

```text
Depth Quality
+
Robot Motion
 ->
visual confidence
```

---

## Phase G — Terrain Belief Fusion

实现：

```text
Current Visual Terrain
+
Propagated Memory
+
Visual Confidence
+
Motion Uncertainty
 ->
Terrain Belief
```

---

## Phase H — Student Policy

构建 Student：

```text
Proprioception
+
Terrain Belief
 ->
12 joint actions
```

---

## Phase I — Behavior Cloning Initialization

先使用 Teacher 数据对 Student 做初始监督训练。

避免 Student 从随机策略开始 DAgger。

---

## Phase J — DAgger

让 Student rollout。

每一步 Teacher 使用 privileged observation 给出 expert action。

聚合：

```text
(O_student, a_teacher)
```

持续训练 Student。

---

## Phase K — Visual Failure Curriculum

DAgger 中逐步提高视觉退化强度：

```text
clean
 ->
weak noise
 ->
short dropout
 ->
strong dropout
 ->
multi-frame failure
```

---

## Phase L — Joint Fine-tuning

在各模块已经能够独立工作的情况下，再考虑：

```text
perception
memory
gate
student
```

部分联合优化。

不要从一开始就所有模块 end-to-end 同时训练。

---

# 16. 推荐的模块划分

后续实现时尽量保持模块边界清晰。

建议概念上至少包含：

```text
VisualGapEncoder / GapPerception
TerrainMemory
EgoMotionEstimator
MemoryPropagator
VisualReliabilityEstimator
TerrainBeliefFusion
StudentPolicy
DAggerCollector / DAggerTrainer
VisualCorruption
```

具体类名可以根据当前代码库风格调整。

不要为了套用这些名字而破坏已有工程结构。

---

# 17. 关键监督信号

仿真中应尽可能使用 ground truth 作为训练标签。

## Visual Perception

```text
Depth -> Gap GT
```

损失：

```text
L_gap
```

---

## Ego-Motion

```text
Proprio History -> Ground-truth relative pose
```

损失：

```text
L_motion
```

---

## Memory Propagation

比较：

```text
propagated gap position
vs.
current ground-truth gap position
```

损失：

```text
L_memory
```

---

## Reliability Gate

可以根据视觉 corruption level、视觉检测误差或人工定义可靠性标签进行监督。

损失：

```text
L_gate
```

---

## Student

```text
Student action
vs.
Teacher action
```

损失：

```text
L_action
```

最终联合目标可概念化为：

```text
L_total =
lambda_action * L_action
+ lambda_gap * L_gap
+ lambda_motion * L_motion
+ lambda_memory * L_memory
+ lambda_gate * L_gate
```

具体权重后续再确定。

---

# 18. 本项目必须重点验证的指标

最终论文不是只验证 Student 能不能 leap。

至少应考虑：

```text
Gap crossing success rate
```

```text
Gap position estimation error
```

```text
Ego-motion estimation error
```

```text
Memory propagation drift
```

```text
Visual reliability prediction quality
```

```text
Student vs Teacher action error
```

以及最重要的：

```text
Success Rate
vs.
Visual Dropout Duration
```

---

# 19. 核心 Ablation

后续必须支持以下消融实验。

```text
Baseline:
Vision only
```

```text
+ Memory
```

```text
+ Memory Propagation
```

```text
+ Reliability Gate
```

```text
Full Model
```

理想结果应该表现为：

```text
正常视觉条件：
Baseline ≈ Full

视觉短时退化：
Baseline 显著下降
Full Model 保持较高成功率
```

这才真正证明本方案解决的是：

```text
Visual Temporal Failure
```

而不是简单增加网络容量。

---

# 20. 当前方案与普通 History Encoder 的区别

请特别注意：

本项目中的：

```text
Terrain Memory
```

不等于：

```text
Proprioception History Encoder
```

History Encoder 保存 / 编码的是：

```text
机器人过去的运动状态
```

Terrain Memory 保存的是：

```text
机器人过去已经看到的环境
```

两者的作用不同。

本项目的关键链条是：

```text
Reliable Visual Observation
        ->
Historical Terrain Memory
        ->
Proprioceptive Ego-motion
        ->
Memory Propagation
        ->
Reliability-aware Fusion
```

---

# 21. 本项目当前最重要的创新点

Agent 在后续实现中必须保护这三个核心设计，不要无意中退化成普通视觉策略。

## Innovation 1 — Temporal Terrain Memory

保存最近可靠视觉观测中的多个 Gap，使地形感知具有时间连续性。

---

## Innovation 2 — Proprioceptive Ego-Motion-Based Memory Propagation

利用本体感知历史估计机器人自身运动，并将历史 Gap 坐标传播到当前机器人坐标系。

---

## Innovation 3 — Reliability-Aware Visual-Memory Fusion

在线估计当前视觉可靠性，在当前视觉和历史地形预测之间进行自适应融合。

---

# 22. 设计原则

后续编码时遵循以下原则。

### 原则 1

不要修改已经训练好的 Teacher，除非明确要求。

### 原则 2

不要把 privileged terrain 输入 Student。

### 原则 3

不要让 Student 直接访问仿真 ground-truth robot pose。

Ground truth pose 只能用于训练 Ego-Motion Estimator 或计算 loss。

### 原则 4

不要让 Terrain Memory 直接读取未来 ground truth Gap。

Memory 的真实运行路径必须来源于：

```text
visual observation
+
ego-motion propagation
```

### 原则 5

不要用 ground truth visual reliability 直接作为最终部署输入。

Ground truth 可以用于训练，但部署时 reliability 必须由可获得信息估计。

### 原则 6

优先模块化实现和单元测试。

在各感知模块验证正确之前，不要直接进入全系统 end-to-end 训练。

### 原则 7

所有新增模块必须同时考虑：

```text
training mode
deployment mode
```

避免使用实机不可获得的信息。

---

# 23. 训练信息与部署信息必须严格区分

## Simulation / Training Only

可以使用：

```text
ground-truth terrain
ground-truth gap geometry
ground-truth base pose
ground-truth velocity
privileged physical parameters
teacher privileged observation
```

用于：

```text
supervision
teacher query
loss computation
evaluation
```

---

## Student Deployment Available

只能使用：

```text
depth image
IMU
joint position
joint velocity
previous action
foot contact
other onboard proprioception
internal recurrent/history state
```

最终任何部署网络的 forward path 中，都不能偷偷包含 privileged information。

---

# 24. 对现有代码库的要求

在开始修改代码前，Agent 应先：

1. 阅读当前项目目录结构；
2. 找到 Teacher policy 的加载位置；
3. 找到 observation 构造位置；
4. 找到 depth camera pipeline；
5. 找到 terrain / gap generation；
6. 找到 base state / root state；
7. 找到 PPO / runner；
8. 找到 policy network；
9. 找到 rollout buffer；
10. 找到保存和加载 checkpoint 的逻辑。

先输出代码结构分析，再开始修改。

不要在不了解现有代码数据流的情况下直接新建一套平行框架。

---

# 25. Agent 后续收到具体开发任务时的工作方式

每次开始一个模块前：

1. 先说明当前模块在整体系统中的作用；
2. 找出代码库中最合适的接入位置；
3. 明确输入 tensor shape；
4. 明确输出 tensor shape；
5. 明确训练时 supervision 来源；
6. 明确 deployment 时是否可获得；
7. 再修改代码；
8. 修改后说明数据流变化；
9. 给出最小测试方法；
10. 不要一次修改过多无关文件。

---

# 26. 当前项目状态

当前状态：

```text
[✓] Teacher Policy 已训练完成

[ ] Multi-Gap Visual Perception
[ ] Terrain Memory
[ ] Ego-Motion Estimator
[ ] Memory Propagation
[ ] Visual Reliability Gate
[ ] Terrain Belief Fusion
[ ] Student Policy
[ ] BC Initialization
[ ] DAgger
[ ] Visual Failure Curriculum
[ ] Joint Fine-tuning
[ ] Ablation
[ ] Sim-to-Real Deployment
```

---

# 27. 现阶段最优先实现的内容

在下一步具体编码任务开始前，优先级为：

```text
P0:
梳理现有代码中 Teacher、Observation、Terrain、Depth 的数据流

P1:
增加训练数据采集接口

P2:
实现 Multi-Gap GT 表示和视觉感知接口

P3:
实现 Ego-Motion Estimator 的训练数据接口

P4:
实现 Terrain Memory / Propagation

P5:
实现 Reliability Gate / Fusion

P6:
构建 Student + DAgger
```

---

# 28. Agent 必须牢记的最终目标

最终系统不是：

```text
Depth -> Student Policy
```

也不是：

```text
Proprio History -> Terrain Guess
```

而是：

```text
Depth
  ->
Current Terrain Observation
             |
             v
Reliable Observation -> Terrain Memory
                              |
Proprio History -> Ego-motion |
          |                   |
          +--> Memory Propagation
                              |
Current Visual ---------------+
             |
             v
Reliability-aware Fusion
             |
             v
        Terrain Belief
             |
      + Proprioception
             |
             v
        Student Policy
             |
             v
          Leap Action
```

最终研究目标：

> 让 Go2 在连续多 Gap leap 过程中，即使深度视觉由于高速运动出现短时退化，也不会立即失去对前方 Gap 的认知，而是利用历史可靠视觉信息与本体自运动估计维持连续地形感知，并通过 Teacher–Student / DAgger 学习鲁棒动作策略。

---

# 29. 当前阶段不要自行做出的假设

在收到进一步指令前，不要自行决定：

- Gap 最大数量；
- depth image resolution；
- proprioception 具体维度；
- history window 长度；
- memory tensor shape；
- GRU / LSTM hidden size；
- visual encoder architecture；
- gate network architecture；
- DAgger mixing schedule；
- loss weights；
- visual corruption 参数；
- Student actor 具体结构。

这些参数应先从现有代码、Teacher observation 和训练配置中确认，再确定实现。

---

# 30. 给 Agent 的最终指令

你当前的第一任务不是立即编码。

你需要先：

1. 理解上述完整方案；
2. 阅读现有代码库；
3. 将现有代码的数据流映射到本方案；
4. 指出哪些组件已经存在；
5. 指出哪些组件需要新增；
6. 指出哪些文件最可能需要修改；
7. 明确 Teacher 与 Student 各自的 observation；
8. 明确训练可用信息和部署可用信息的边界；
9. 输出一个分阶段实现计划；
10. 等待下一条具体编码指令。

除非明确要求，否则不要一次性实现整个系统。
