# 909 阶段 4：新教师 DAgger Round 3–4 训练后评估

日期：2026-09-09。

## 训练产物

训练已正常结束，当前轮追加 200 次迭代，从 `model_600.pt` 继续到 `model_800.pt`。

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/
  Sep09_10-45-35_teacher24000_2g_reactive_DAggerR3_adapters_v1
```

基线来自 `Sep08_17-20-15_teacher24000_2g_reactive_DAggerR2_adapters_v1/model_600.pt`；
教师为 `Sep08_11-03-32_exact_2g_fullrandom_safe_from23400_v2_env256/model_24000.pt`。

- 学习率 `1e-4`，每次迭代 2 个学习 epoch，64 个离线序列环境，seed `10007`。
- 数据采样从轨迹第 0 帧开始，不截取最新轨迹子集。
- 实际可训练模块为 `encoders.0`、`memory_a`、`memory_s`、`state_estimator`，
  合计 871171 / 1764092 参数（49.38%）。动作 MLP 和 Critic 保持冻结。
- 650、700、750、800 四个候选检查点均能在 CPU 加载，迭代号匹配，权重无 NaN/Inf。
- 600 与本轮保存的 policy、asset、control、sensor、terrain、domain_rand、termination
  配置相同。评估使用当前注册任务配置，明确记录命令，不依赖目录名推断配置。
- TensorBoard 记录的动作蒸馏 loss：第 600 轮为 0.73266，第 790 轮为 1.24079；
  状态估计 loss 对应为 0.22785 和 0.12244。不同记录对应不同批次，不能由此直接判断闭环能力。

`model_800.pt` SHA-256：

```text
46a3667e10d984caa97c4ae010bf6ccec94c5e8c9cadf5a4d76797ebd8d942f6
```

## 数据核对与溯源更正

本轮聚合数据共 5433 条完整轨迹、525387 帧。新增三个采集批次均已有
`validation_pass=true` 的全量报告，终止标志、有限值和时序检查通过。

| 数据来源 | 轨迹 | 帧数 | 成功 / 失败 | 实际执行来源 |
| --- | ---: | ---: | ---: | --- |
| teacher24000 正式 train | 1732 | 149228 | 1732 / 0 | 教师示范 |
| Sep08_15-59-30 | 1223 | 133765 | 487 / 736 | model_200 学生采样动作 |
| Sep08_16-57-30 | 1262 | 112739 | 1228 / 34 | 教师示范 |
| Sep08_18-20-18 | 1216 | 129655 | 902 / 314 | model_400 学生采样动作 |

重要更正：

1. `Sep08_16-57-30` 的 metadata 记录 `collection.runner=DemonstrationSaver`，
   没有 `dagger_provenance`。根据 `collect.py` 的实际分支，此批由教师控制，不能计为
   model_400 的学生状态 DAgger 数据；保存了学生路径并不代表学生实际执行。
2. 两个真正的 DAgger 批次都设置 `student_action_sample_std=0.1`。采集器在此值
   大于零时调用 `training_policy.act()`；metadata 中 `student_deterministic` 的文字
   与执行逻辑不一致，应按“学生采样动作、教师确定性标签”解释。本次不修改原始 metadata。
3. 三个采集批次均使用 seed 10004，完整几何指纹集合完全相同，合并后仍只有 16 组。
   加上基础教师训练集的 7 组，所有训练数据总计 23 组物理几何。
4. 新增 `18-20-18` 批次只有 16 个不同动力学配置；1216 条轨迹并不等于 1216 个
   独立动力学取值。它增加了学生状态样本，但没有增加赛道几何多样性。

因此，结构审计通过不代表状态来源或分布覆盖自动满足最终验收要求。

## 闭环筛选协议

筛选种子 `11001`；模型 600、625、650、700、750、800；每个模型两种模式各 48 回合。
每次使用 16 个仿真环境，恰好两个 Gap，固定速度 1.65 m/s，回合上限 8 秒。
保留任务原生 Gap 宽度与间距分布。完整动力学随机化模式在报告中标作 `flat_randomized`：
这是任务原生平整表面，摩擦、质量、质心、电机强度、初态和本体传感器延迟随机化保留。
nominal 使用原有 `--nominal` 定义；未使用任何 oracle、teacher_control 或 TTBE。

成功判据为越过最终 Gap 后 0.50 m，并连续 5 个控制步满足落地条件。
检查全环境关节位置、速度、力矩和动作的最长连续限位，门槛为 5 个控制步（约 0.1 s）。
循环状态由评估器在 episode reset 时清零。

本轮为候选筛选，不是独立最终验收。最终还需要新测试种子、速度覆盖和短平台分桶。
脚本自带的 `gap_bins` 按最后一个 Gap 的宽度分桶，不能直接当作“两 Gap 最大宽度”的分桶。
阶段事件为独立物理标志，不保证逐级嵌套；条件通过率使用事件交集计算。

评估产物与可复现脚本：

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/
  Sep09_10-45-35_teacher24000_2g_reactive_DAggerR3_adapters_v1/
  posttrain_screen_20260909.BCzcYU/
    run_evaluations.py
    screening/commands.json
    screening/results.json
    screening/model_<iteration>_<mode>_seed11001/
      console.log
      summary.json
      episodes.csv
      proprioception.csv
    screening625/commands.json
    screening625/results.json
```

命令清单包含检查点 SHA-256、评估器 SHA-256、开始/结束时间和退出码。

## 筛选结果

| 检查点 | nominal | 完整动力学随机化 |
| --- | ---: | ---: |
| **model_600（基线）** | **35/48（72.92%）** | **28/48（58.33%）** |
| model_625 | 32/48（66.67%） | 28/48（58.33%） |
| model_650 | 23/48（47.92%） | 27/48（56.25%） |
| model_700 | 29/48（60.42%） | 25/48（52.08%） |
| model_750 | 29/48（60.42%） | 28/48（58.33%） |
| model_800 | 28/48（58.33%） | 21/48（43.75%） |

六个检查点的四类限位都没有持续至少 5 个控制步的 episode。所有新检查点均未形成
优于 `model_600.pt` 的 nominal / 随机化折中：625 和 750 只追平基线随机化结果，
nominal 分别下降 6.25 和 12.50 个百分点；800 在两种模式下都明显退化。因此本轮
不替换基线，也不对新检查点运行正式 3×100 验收。

基线 `model_600.pt` 的阶段统计：

| 模式 | Gap1 | Gap1 后平台稳定 | 接近 Gap2 | Gap2 | 最终稳定成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| nominal | 48/48 | 28/48 | 28/48 | 43/48 | 35/48 |
| 完整随机化 | 48/48 | 28/48 | 26/48 | 35/48 | 28/48 |

新 seed 11001 同时暴露出 nominal 泛化不足。当前缺口不只是动力学随机化：基线在
关闭动力学、初态、proprio 延迟和 Perlin 后仍只有 72.92%。本轮新增数据重复同一
16 组物理几何，且新增两批学生状态来自 model_200/model_400，不包含当前 model_600
的闭环状态。这与新种子表现不足一致。下一轮首先应使用 `model_600.pt` 在多个新采集
种子上生成纯学生控制的 DAgger 数据，扩大几何和动力学覆盖；不继续沿本轮 625–800
检查点追加训练。

## 当前结论与下一步

阶段 4 仍未完成，阶段 5 TTBE 暂不启动。下一步按以下顺序执行：

1. 保留 `model_600.pt` 为学生起点，使用 `model_24000.pt` 生成标签。
2. 至少使用 3 个此前未采集的种子，每个种子生成独立物理赛道，保留成功和失败；
   首轮使用确定性学生动作，避免把动作噪声和基础泛化缺口混在一起。
3. 每个批次全量审计，并检查几何指纹与现有 23 组训练几何的交集和新增数量。
4. 联合原数据与新多种子 model_600 状态训练保守分支。先降低学习率、减少 epoch，
   并至少保存 25-iteration 检查点，防止当前观察到的早期闭环退化。
5. 在相同筛选种子上与 model_600 对照；只有同时保持 nominal 并提高随机化通过率的
   候选才扩大评估。达到筛选门槛后，再执行 nominal 与完整随机化各 3×100 正式验收。

采集器的后续版本已更正 `execution_action_source`：动作噪声大于零时记录
`student_sampled`，为零时记录 `student_deterministic`。旧数据保留原始 metadata，
本报告对旧字段作事实更正，不回写历史证据。

## Round 4 后续执行（最新状态）

上节提出的多种子确定性学生采集与保守训练已经执行完毕。本节结果晚于并取代上节
“保留 model_600 为当前最佳学生”的阶段性结论。

### 新增多种子 DAgger 数据

使用 `model_600.pt` 纯学生确定性控制、`model_24000.pt` 提供确定性特权标签，
`teacher_prob=0`、`action_std=0`，保留成功和失败轨迹。采集使用 16 个并行环境，
启用部署一致的力矩安全投影及 0.95 硬件速度裕量。

| 采集 seed | 轨迹 | 帧数 | 成功 / 失败 | 几何组 | 动力学组 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12001 | 414 | 47872 | 285 / 129 | 16 | 16 |
| 12002 | 407 | 43681 | 282 / 125 | 16 | 16 |
| 12003 | 430 | 47157 | 310 / 120 | 16 | 16 |
| **合计** | **1251** | **138710** | **877 / 374** | **48** | — |

三个批次均通过全量 `validation.json` 检查。三批几何集合两两不相交，且与此前训练
数据的 23 组几何无交集；训练数据几何覆盖由 23 组扩大到 71 组。metadata 明确记录
`execution_action_source=student_deterministic`、学生/教师精确检查点、seed 和
`failed_trajectories_retained=true`。

数据根目录：

```text
legged_gym/logs/go2_compact_two_gap_reactive_dagger/
  round4_model600_teacher24000_multiseed/
```

### 保守聚合训练

训练从 `model_600.pt` 继续，只使用通过溯源核对的 teacher24000 正式训练集及上述
三个新批次；排除 Round 3 中重复几何和来源表述有误的旧聚合批次。实际加载 2983 条
轨迹、287938 帧。

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/
  Sep09_14-44-44_teacher24000_2g_reactive_DAggerR4_multiseed_conservative_lr2e5_e1/
```

- 离线整轨迹训练，学习率 `2e-5`，每次迭代 1 个 epoch，seed `12010`。
- 可训练模块仍为 `encoders.0`、`memory_a`、`memory_s`、`state_estimator`；动作 MLP
  与 Critic 冻结。
- 共训练 100 次迭代，保存 `model_625/650/675/700.pt`；四个检查点均通过有限值和
  迭代号检查。

### 单种子检查点筛选

筛选协议与 Round 3 相同：seed 11001，每种模式 48 回合，两个 Gap，1.65 m/s，
无 oracle。

| 检查点 | nominal | 完整动力学随机化 |
| --- | ---: | ---: |
| model_600（匹配基线） | 35/48（72.92%） | 28/48（58.33%） |
| model_625 | 29/48（60.42%） | 24/48（50.00%） |
| model_650 | 33/48（68.75%） | 30/48（62.50%） |
| **model_675** | **38/48（79.17%）** | **30/48（62.50%）** |
| model_700 | 32/48（66.67%） | 34/48（70.83%） |

所有评估均无持续至少 5 个控制步的关节位置、速度、力矩或动作限位。

### 同协议三种子复核

对 Pareto 候选 `model_675`、`model_700` 及旧基线 `model_600` 使用完全相同的
seed 11001、11002、11003，每种子每模式 48 回合。这样避免将旧 9411–9413 正式
评估与本轮不同测试样本直接比较。

| 检查点 | nominal（3×48） | 完整动力学随机化（3×48） | 相对 model_600 |
| --- | ---: | ---: | --- |
| model_600 | 116/144（80.56%） | 92/144（63.89%） | 基线 |
| **model_675** | **118/144（81.94%）** | **98/144（68.06%）** | **nominal +2，随机化 +6** |
| model_700 | 111/144（77.08%） | 107/144（74.31%） | nominal -5，随机化 +15 |

逐种子成功数：

| 检查点 | nominal 11001 / 11002 / 11003 | 随机化 11001 / 11002 / 11003 |
| --- | --- | --- |
| model_600 | 35 / 40 / 41 | 28 / 33 / 31 |
| model_675 | 38 / 40 / 40 | 30 / 36 / 32 |
| model_700 | 32 / 39 / 40 | 34 / 37 / 36 |

`model_675` 在匹配评估中同时保持并小幅提高 nominal，同时提高随机化，因此按预先
约定的保守规则替代 `model_600`，成为当前 Reactive Student 基线。其 SHA-256 为：

```text
f2e2d3af92aca8cd9165221a369fbeb98caa3396b560f1ccb85cbf8efedf511f
```

`model_700` 是随机化优先的诊断分支，不替代保守基线。两者的差异说明本轮主要增强了
动力学鲁棒性，但 nominal 上限仍不足。将 675 与 700 权重线性插值的中点候选在 seed
11001 仅得到 nominal 33/48、随机化 30/48，未获得更优折中，故不再扩大插值搜索。

完整证据位于：

```text
.../Sep09_14-44-44_teacher24000_2g_reactive_DAggerR4_multiseed_conservative_lr2e5_e1/
  posttrain_screen_20260909/
    screening/results.json
    cross_seed_validation/results.json
    matched_baseline_600/results.json
    interpolation_687_screen/results.json
```

### 最新结论与 Round 5 计划

阶段 4 仍未通过：`model_675` 的快速复核为 81.94% / 68.06%，低于 90% / 80%；
因此不执行成本更高、结论几乎确定不通过的 3×100 正式验收，也不启动 TTBE。

下一轮应以 `model_675` 为学生状态分布重新采集，继续使用 teacher24000 标签和新几何
种子。至少包含一个 nominal 批次和两个完整随机化批次：前者针对仍约 8 个百分点的
基础控制/落地缺口，后者针对约 12 个百分点的动力学缺口。训练仍冻结动作 MLP，使用
不高于 `2e-5` 的学习率并缩短保存间隔；先在三种子 48 回合协议上与 model_675 严格
对照，只有同时保持 nominal 并提高随机化后才进入正式 3×100 验收。

## Round 5 执行结果（最新状态）

上述 Round 5 采集和保守训练已经执行。本节取代“Round 5 计划”，但不改变
`model_675.pt` 为当前最佳保守基线的结论。

### model_675 定向 DAgger 数据

三个批次继续使用 teacher24000 确定性标签、纯 model_675 确定性学生控制，保留失败
轨迹。seed 12101 使用 nominal 域；12102、12103 使用完整动力学随机化域。

| 采集 seed / 模式 | 轨迹 | 帧数 | 成功 / 失败 | 几何组 | 动力学组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12101 / nominal | 425 | 47702 | 307 / 118 | 16 | 1 |
| 12102 / 随机化 | 417 | 47469 | 259 / 158 | 16 | 16 |
| 12103 / 随机化 | 414 | 47863 | 324 / 90 | 16 | 16 |
| **合计** | **1256** | **143034** | **890 / 366** | **48** | — |

三批均通过全量 `validation.json`。Round 5 内部 48 组几何两两不重叠，与 Round 4
的 48 组几何也无交集；nominal 只有一个动力学配置是关闭动力学随机化后的预期结果。
所有批次均记录 `student_deterministic`、精确学生/教师检查点、seed，并保留失败。

```text
legged_gym/logs/go2_compact_two_gap_reactive_dagger/
  round5_model675_teacher24000_targeted/
```

### 联合适配训练

第一条分支从 model_675 开始，聚合 teacher24000 正式数据、Round 4 和 Round 5，
共 4239 条轨迹、430972 帧。训练 `encoders.0`、`memory_a`、`memory_s`、
`state_estimator`，冻结动作 MLP 与 Critic；学习率 `1e-5`、1 epoch、100 次迭代，
每 10 轮保存。

```text
Sep09_16-43-28_teacher24000_2g_reactive_DAggerR5_targeted_lr1e5_e1
```

seed 11001 nominal 扫描结果：

| 检查点 | 680 | 690 | 700 | 710 | 720 | 730 | 740 | 750 | 760 | 770 | 775 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 成功 / 48 | 32 | 35 | 31 | 33 | 30 | 34 | 33 | 34 | 34 | 32 | 35 |

全部低于 model_675 的 38/48，因此未运行随机化筛选。

### 模块消融训练

为区分退化来自速度估计还是视觉/Actor 路径，使用相同数据、学习率和 1 epoch 训练
两个独立 50-iteration 分支，每 5 轮保存：

1. 速度估计分支只训练 `memory_s`、`state_estimator`，274051 个参数（15.53%）。
2. 视觉/Actor 分支只训练 `encoders.0`、`memory_a`，597120 个参数（33.85%）。

| 分支 | 680 | 685 | 690 | 695 | 700 | 705 | 710 | 715 | 720 | 725 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 速度估计，成功 / 48 | 32 | 35 | 29 | 33 | 31 | 29 | 31 | 30 | 31 | 32 |
| 视觉/Actor，成功 / 48 | 33 | 30 | 28 | 33 | 35 | 28 | 34 | 29 | 32 | 35 |

两条分支同样未达到 38/48。为排除保存间隔仍过大，又做了可审计的小步权重线搜索：

- model_675 → 速度分支 model_685，`alpha=0.25`：33/48。
- model_675 → 视觉分支 model_700，`alpha=0.10`：29/48。

小步插值仍退化，因而本轮不继续扩大插值或运行随机化评估。上述全部评估均无持续
至少 5 个控制步的位置、速度、力矩或动作限位。

### Round 5 结论与下一步约束

Round 5 没有产生替代检查点，当前最佳仍为 Round 4 `model_675.pt`：匹配三种子快速
复核 nominal 118/144（81.94%）、完整随机化 98/144（68.06%）。阶段 4 未完成，
TTBE 和正式 3×100 验收仍不启动。

新增数据本身通过了完整性、时序、几何覆盖和来源审计；失败集中在“用教师动作标签
继续回归后，已有学生闭环行为被破坏”。下一步不应重复相同的采集—全量动作回归，
而应先加入冻结 `model_675` 的动作锚定/信赖域损失：非关键帧约束新策略接近基线，
Gap 接近、腾空、落地及失败前窗口再提高 teacher24000 模仿权重。实现后先用现有
Round 5 数据做小规模消融，并继续以 38/48 nominal 作为硬门槛；只有过门槛的分支才
评估随机化。这样可直接检验“保留已有控制能力，只在失败状态修正”的假设。

## 2026-09-14：Compact reward Critic 与锚定 Action-head PPO

在 Round 5 动作回归未产生替代模型后，补做了 outcome-driven PPO 两阶段实验。
第一阶段从 Round 4 `model_675.pt` 加载完整学生，只训练 `critic_encoders`、
`memory_c` 和 `critic`，动作路径保持冻结：

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/
  Sep10_10-52-10_model675_compact_reward_critic_lr1e4_e1_randomized/
```

该分支训练 50 iterations，保存 `model_700.pt` 和 `model_725.pt`。逐张量审计确认，
两者相对 `model_675.pt` 的 33 个部署动作路径张量完全相同，只有 18 个 Critic 张量
发生变化。因此不同 checkpoint 的闭环成功数差异来自 Isaac Gym 非确定性，不能解释
为策略改善；Critic-only checkpoint 不参与学生基线替换。

第二阶段新增 `--train_compact_reward_action_head` 安全模式：加载已经适配 compact
reward 的 Critic，冻结 Critic、视觉编码器、Actor/Estimator GRU 和状态估计器，只训练
最终 Actor MLP，并强制要求正的冻结参考动作锚定系数。烟测确认只有 8 个 `actor.*`
张量变化且全部有限。正式短分支配置为学习率 `1e-5`、动作锚定系数 10、1 epoch、
10 iterations、每 2 轮保存：

```text
legged_gym/logs/distill_compact_two_gap_reactive_student_go2/
  Sep14_14-16-21_model675_compact_reward_action_head_ppo_anchor10_lr1e5_e10/
```

相对 Critic `model_700.pt`，`model_702` 到 `model_710` 仅有 Actor MLP 变化，参数相对
L2 漂移从 0.038% 缓慢增加到 0.057%，未出现 NaN/Inf。seed 11001 nominal 扫描为：

| checkpoint | model_702 | model_704 | model_706 | model_708 | model_710 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 成功 / 48 | 30 | 31 | 27 | **33** | 32 |

最佳 `model_708` 的 randomized 初筛为 24/48（50.00%），低于同一当前代码下重新评估
的 `model_675` 29/48（60.42%），因此不扩展到其余种子。阶段事件显示，`model_708`
在 randomized 下把 Gap1 后平台稳定从 30/48 提高到 36/48，但 Gap2 条件通过率从
89.29% 降至 81.82%，最终稳定 / Gap2 通过从 85.29% 降至 75.00%；局部落地改善被
后半程退化抵消。

当前结论：这条 Actor-head PPO 没有形成同时保持 nominal 与 randomized 的 Pareto
改善，不替换 Round 4 `model_675.pt`。所有新增闭环评估均无持续至少 5 个控制步的
关节位置、速度、力矩或动作限位。完整命令、checkpoint/evaluator 哈希及结果位于上述
两个目录的 `*_scan*`、`*_recheck*` 和 `action_head_*` 子目录。
