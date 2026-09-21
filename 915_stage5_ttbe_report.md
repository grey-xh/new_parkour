# 2026-09-15：Stage 5 / TTBE P2 训练与验收

## 当前状态

TTBE 已接入双 Gap 学生。已完成 P2e 运动头 150 轮 + P2f 融合适配 150 轮，最新研究候选为 P2f `model_850.pt`；623 条完整评估仍未通过 P2 准入。`belief_fusion_alpha=0`，Reactive 控制骨干和其他控制 adapter 冻结，不启动 P3、不替换已准入 Reactive baseline。

Reactive 基线：`Sep09_14-44-44_teacher24000_2g_reactive_DAggerR4_multiseed_conservative_lr2e5_e1/model_675.pt`。无损迁移初始化：`distill_compact_two_gap_student_go2/Sep14_16-17-40_reactive675_ttbe_alpha0_init/model_0.pt`。

## 本轮修复

1. Tracker 退役 Gap1 后会将物理 Gap2 移到本地槽 0，但数据标签槽 0 始终是物理 Gap1。记忆、融合、起跳损失现按 `gap_course_index` / `propagated_gap_course_index` gather 物理标签，未知身份和 tombstone 不参与监督。
2. 可靠性 gate 的两路误差现比较同一身份、同一控制时刻的目标，视觉侧使用重投影后的匹配测量。
3. 空间视觉置信度损失现监督 `raw_visual_confidence`，不再误监督时序替换后的有效置信度。
4. 完整留出评估每个批次清空 `dynamics_memory`，修复最后 15 条轨迹的 GRU batch-size 错误。
5. 增加标签对齐与辅助输出回归测试。全量测试发现旧时序 observer 测试假定 `far_x > near_x`，与当前 yaw-frame 二维几何及环境标签不符；改为验证二维边缘长度与 width 一致，未修改运行时 decoder。

真实前 16 条回放定位：295 个活跃槽/标签错位、30 个错误起跳标签对、66 个 Gap2 起跳窗口帧未获得正确移槽监督。修改不增加参数，不开启真值输入或控制残差。

## 数据与评估协议

数据根目录：`legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/`。

- train：2027 条，190500 帧；heldout：623 条，55122 帧。
- 按物理几何划分，train/heldout 几何组互斥。仅 train 进入优化。
- 使用历史收集数据，不将其称为新收集的 teacher24000 数据；当前配置 teacher checkpoint 为 model_24000。
- 评估 CUDA、batch 16，关闭 oracle 和 regular-gap prior，alpha=0。
- 准入：两 Gap 起跳 near/far P95 ≤0.20 m，匹配率 ≥0.80，Gap2 保持率 ≥0.95，重复帧单调率 ≥0.95；重复身份、身份几何错位、退役计数回退、复活均为 0。
- 64 条是固定排序前缀，用于快速诊断；完整 623 条是更可靠的验收依据。重复使用同一留出集进行选择，未来最终验收应另加独立种子/几何测试集。

## 修复前完整留出基准

Checkpoint：`Sep15_11-30-14_reactive675_TTBE_P2c_takeoff10_lr2e5_e1_seed9413_100it_fromP2b350/model_450.pt`。
结果：同目录 `heldout_full623_model450/summary.json`。

| 指标 | Gap1 | Gap2 |
|---|---:|---:|
| 起跳事件 | 365 | 332 |
| 起跳匹配率 | 1.000 | 1.000 |
| 起跳 near P95 / m | 0.27406 | 0.38643 |
| 起跳 far P95 / m | 0.26324 | 0.38584 |

Gap2 保持率 1.000；重复帧单调率 0.96974；身份几何错位 21 次；准入 **失败**。

## 修正损失后训练

5 轮 smoke：`Sep15_13-48-40_reactive675_TTBE_P2d_coursealigned_smoke_seed9414/model_455.pt`，已完成。仅允许的 50 个参数 tensor 变化，全部有限，冻结控制参数不变，alpha=0。

正式 run：`legged_gym/logs/distill_compact_two_gap_student_go2/Sep15_13-52-14_reactive675_TTBE_P2d_coursealigned_lr5e5_e1_seed9414_150it_fromP2c450/`。

- 从 model_450 加训 150 轮，目标 model_600；每 50 轮保存。
- seed=9414，64 env，4 minibatches，1 epoch，AdamW lr=5e-5。
- `gap_takeoff_loss_coef=2`，动作蒸馏/latent/terrain forcing 均为 0。
- 冻结 ego-motion 和 Reactive 动作路径；仅训练视觉、时序、contact、height、quality、动态 gate encoder、reliability gate，共 1183194 / 5232057 参数。
- 不将新旧 total loss 直接比较：标签对齐与置信度监督目标已改变。

验证：`rsl_rl/tests/test_multi_gap_student.py` 的 53 项测试全通过；修改的 Python 文件编译通过，限定文件 `git diff --check` 通过。

正式训练已完成，保存 `model_500.pt`、`model_550.pt`、`model_600.pt`。三个 checkpoint 均通过全 state-dict 审计：只允许的 50 个训练 tensor 改变，其他 tensor 逐位不变，全部有限，alpha=0。

### 固定前 64 条快速评估

| 轮次 | Gap1 near/far P95 / m | Gap2 near/far P95 / m | 准入 |
|---|---|---|---|
| 500 | 0.30758 / 0.26956 | 0.22362 / 0.26674 | 失败 |
| 550 | 0.33715 / 0.27502 | 0.29453 / 0.32328 | 失败 |
| 600 | 0.28781 / 0.25160 | 0.18645 / 0.21600 | 失败 |

三次保持率均为 1.000，身份几何错位均为 0，重复帧单调率分别 0.97630 / 0.98003 / 0.97614。相同 CUDA 协议下，与修复前 model_450 的动作序列 SHA256 一致：`b0c5dd1f4674fe74d082cc71b3bc6ae52050bc874fe4af8e699a1b048b95b90e`。

### model_600 完整 623 条验收

结果：正式 run 下 `heldout_full623_model600/summary.json`。

| 指标 | Gap1 | Gap2 |
|---|---:|---:|
| 起跳事件 | 365 | 332 |
| 起跳匹配率 | 1.000 | 1.000 |
| 起跳 near P95 / m | 0.27347 | 0.29634 |
| 起跳 far P95 / m | 0.24990 | 0.30558 |

Gap2 near/far P95 相对 model_450 下降约 23.3% / 20.8%；保持率 1.000，重复帧单调率 0.97191。身份几何错位由 21 降到 15 次，重复身份、退役计数回退、复活均为 0。**仍未通过 P2 准入**：四个起跳边缘 P95 均高于 0.20 m，身份几何错位尚未清零。

完整回放动作序列 SHA256 与 model_450 一致：`3d8cee4fc225c450d2932e8e183c0b996b4fd0596a495957e60ac5817fa25514`。这是同一 CUDA/batch 协议下的回放结果，不应与不同设备/线程协议的历史 CPU 摘要直接比较，也不代表开启 TTBE 后的闭环性能改善。

### P2d 阶段后续工作（历史记录）

保留 model_600 作为最新 P2 候选，不替换已准入 Reactive baseline。P2 未通过前保持 alpha=0，不发布 TTBE 控制策略、不启动 P3。

下一步应优先定位/修正运动估计和长时间不可见时的漂移，再处理剩余身份几何不一致，而非继续只增大起跳损失。本轮 ego-motion 冻结：完整回放 dx 平均有符号误差为 -0.01397 m/步、dy 为 +0.11988 m/步、dyaw 为 -0.07895 rad/步；这些偏差可能影响二维重投影和传播，属于待验证原因，不作为已证实根因。新图像和重复图像帧均有起跳误差尾部，不能仅归因于 stale frame。

完整评估复现命令：

```bash
conda run --no-capture-output -n parkour python legged_gym/legged_gym/scripts/evaluate_t4_belief.py \
  --checkpoint legged_gym/logs/distill_compact_two_gap_student_go2/Sep15_13-52-14_reactive675_TTBE_P2d_coursealigned_lr5e5_e1_seed9414_150it_fromP2c450/model_600.pt \
  --dataset_dir legged_gym/logs/go2_compact_two_gap_reactive_trajs/teacher23400_2g_v2_geometry_split8006_g8/heldout \
  --output_dir legged_gym/logs/distill_compact_two_gap_student_go2/Sep15_13-52-14_reactive675_TTBE_P2d_coursealigned_lr5e5_e1_seed9414_150it_fromP2c450/heldout_full623_model600 \
  --task go2_compact_two_gap_student_v2 --device cuda:0 --batch_size 16 --hold_threshold 0.95
```

## P2e：直接优化 ego-motion（15:41 开始）

用户要求直接优化后，核对训练集固定前 32 条轨迹的 3334 个有效标签。用 `base_pose_track` 前后两帧重建上一帧 yaw 坐标系下平移及 wrap 后 Euler 差值，六轴最大误差为 `[7.45e-9, 1.86e-9, 0, 2.38e-7, 2.38e-7, 2.38e-7]`；没有发现运动标签坐标、尺度或一步时序错位。真实标签 dy 绝对值 P95 约 0.01337 m/步，与模型平均 +0.11988 m/步偏置明显不同。

Run：`legged_gym/logs/distill_compact_two_gap_student_go2/Sep15_15-41-15_reactive675_TTBE_P2e_ego_only_lr1e3_e1_seed9415_150it_fromP2d600/`。

- 从 model_600 加训 150 轮，目标 model_750；每 50 轮保存。
- 仅 `ego_motion_head` 可训练，其余整个 state-dict 冻结；alpha=0。
- seed=9415，64 env，4 minibatches，1 epoch，AdamW lr=1e-3。
- ego mean 损失系数 10，uncertainty 0.1；动作/latent/terrain forcing 及 visual、visibility、memory、fused、takeoff、reliability 损失系数为 0。
- 仅 train 进入梯度，保存后在相同 heldout/CUDA 协议下比较运动误差、起跳 P95、身份几何错位及动作摘要。运动头误差下降不等同于融合感知准入。

model_650 参数审计通过：仅 ego 头 6 个 tensor 改变，其他 state-dict 逐位不变，全部有限，alpha=0。固定前 64 条评估中，dy P95 由 0.33297 降至 0.01419 m/步、dyaw 由 0.26555 降至 0.03045 rad/步，重复帧单调率由 0.97614 升至 0.99813。但 Gap1 起跳 near/far P95 为 0.27959 / 0.26624 m，Gap2 为 0.23930 / 0.24817 m，仍未准入，且未同步改善起跳误差。

P2e 已完成，保存 model_650 / 700 / 750，三者均通过 ego-only 6 tensor 审计。快速评估如下（均 64 条，匹配率/保持率 1.000，身份几何错位 0，仍未准入）：

| checkpoint | Gap1 near/far P95 / m | Gap2 near/far P95 / m | 重复帧单调率 |
|---|---|---|---:|
| 650 | 0.27959 / 0.26624 | 0.23930 / 0.24817 | 0.99813 |
| 700 | 0.24566 / 0.23467 | 0.21273 / 0.23559 | 0.99301 |
| 750 | 0.24970 / 0.24118 | 0.21673 / 0.23557 | 0.99506 |

选择 model_700 进行后续融合适配：与 750 相比，700 的 dx/dy/dz 有符号偏置绝对值更小（700 为 0.00088 / 0.00568 / 0.00015 m/步；750 为 0.00142 / 0.01181 / 0.00772），dy/dz P95 也更小。750 的 yaw 更优，不称 700 对所有轴都最优。选择依据是重复使用的 64 条验证子集，仍需要独立最终测试集。

### P2e model_700 完整留出结果

`heldout_full623_model700/summary.json`：623 条 / 55122 帧，Gap1 起跳 near/far P95 0.30606 / 0.29456 m，Gap2 0.30973 / 0.31780 m；两 Gap 起跳匹配率和 Gap2 保持率均 1.000。重复帧单调率 0.99776，身份几何错位 **0**（model_600 为 15），重复身份/退役回退/复活均为 0。完整 dx/dy/dyaw 运动 P95 分别 0.01470 m / 0.01164 m / 0.02243 rad，明显低于 model_600 的 0.05477 m / 0.33717 m / 0.27192 rad。

运动头优化改善了传播和身份指标，但起跳 P95 仍不满足 0.20 m，且不优于 model_600 的所有边缘误差，因此未准入。完整回放动作 SHA256 仍为 `3d8cee4fc225c450d2932e8e183c0b996b4fd0596a495957e60ac5817fa25514`，与 model_600 相同。

## P2f：新运动头下的融合适配

从 P2e model_700 继续训练 150 轮，完成到 model_850，每 50 轮保存。seed=9416，64 env，4 minibatches，1 epoch，AdamW lr=1e-4，takeoff loss=2；恢复正常 TTBE 感知损失，动作/latent/terrain forcing 为 0。冻结新 ego 头和整个控制路径，仅训练 P2d 相同的 7 个 TTBE 模块；alpha=0。参数边界与完整评估已完成，结果如下。

Run：`legged_gym/logs/distill_compact_two_gap_student_go2/Sep15_15-50-12_reactive675_TTBE_P2f_fusion_after_ego700_lr1e4_e1_seed9416_150it/`。

P2f model_750（区别于 P2e 同轮次文件）审计通过：仅允许的 50 个 TTBE tensor 变化，新运动头/控制路径/其他 state-dict 逐位不变，全部有限、alpha=0。64 条快速评估：Gap1 起跳 near/far P95 0.24598 / 0.23282 m，Gap2 0.19414 / 0.21961 m；身份几何错位 0，匹配率/保持率 1.000，重复帧单调率 0.99327，仍未准入。动作 SHA256 与此前 64 条回放一致。

P2f 已完成到 model_850，750 / 800 / 850 均通过相同 50 tensor 冻结边界审计。未修改运行时代码，未将 heldout 放入训练，未开启控制残差。

| P2f checkpoint | Gap1 near/far P95 / m | Gap2 near/far P95 / m | 重复帧单调率 |
|---|---|---|---:|
| 750 | 0.24598 / 0.23282 | 0.19414 / 0.21961 | 0.99327 |
| 800 | 0.32339 / 0.29224 | 0.18394 / 0.16716 | 0.99383 |
| 850 | 0.23608 / 0.20506 | 0.24869 / 0.26414 | 0.99300 |

以上 64 条回放均匹配率/保持率 1.000，身份几何错位 0，整体未准入。按四个边缘 P95 的最大值，750 是该子集上最均衡候选，850 是最新训练文件，800 虽 Gap2 两边缘达标但 Gap1 明显退步。750 与 850 的完整 623 条比较见下节，不把该子集结果当作最终准入。

### P2f 完整 623 条评估与最终结论

两次均为 55122 帧，Gap1 / Gap2 起跳事件 365 / 332，匹配率和 Gap2 保持率均 1.000。

| checkpoint | Gap1 near/far P95 / m | Gap2 near/far P95 / m | 身份几何错位 | 重复帧单调率 |
|---|---|---|---:|---:|
| P2d 600（本轮起点） | 0.27347 / 0.24990 | 0.29634 / 0.30558 | 15 | 0.97191 |
| P2e 700（优化运动头） | 0.30606 / 0.29456 | 0.30973 / 0.31780 | 0 | 0.99776 |
| P2f 750（零错位备选） | 0.29807 / 0.29637 | 0.27129 / 0.29245 | 0 | 0.99755 |
| P2f 850（最新候选） | 0.26565 / 0.25753 | 0.23837 / 0.26512 | 1 | 0.99755 |

最新 model_850 相对本轮起点 model_600：Gap2 near/far P95 下降约 19.6% / 13.2%，四个边缘 P95 的最大值由 0.30558 降到 0.26565 m；Gap1 far 略有回退。身份几何错位由 15 降到 1，但不是零。model_750 有零错位优势，完整边缘误差则不如 850；保留作为对照，不称其整体更优。

**两者均未准入**：所有完整起跳 near/far P95 仍高于 0.20 m，最新候选还存在 1 次身份几何错位。所有完整评估的重复身份、退役计数回退、复活均为 0。最新 1 次错位记录在 `heldout_full623_model850/identity_mismatches.csv`（轨迹排序索引 488，step 86），仅用于诊断，不把该留出标签用于训练。

两个候选的完整动作序列 SHA256 均为 `3d8cee4fc225c450d2932e8e183c0b996b4fd0596a495957e60ac5817fa25514`，与本轮起点完全一致。优化的是 TTBE 运动/感知输出，不宣称机器人闭环成功率提高；alpha 始终为 0。

Checkpoint SHA256：

- P2f model_850：`f4513b6c6ce81e1287dc89a229390e96fa5f215d2eb0232ea1591af679f42cf7`。
- P2f model_750：`8e491c831fce20ec92534fa121dcfc350929a37c388f68c67e0a4f9c48efacc9`。

结果文件：P2f run 下 `heldout_full623_model750/summary.json`、`heldout_full623_model850/summary.json`。两阶段训练与所有本轮评估均已完成，无遗留训练进程。没有修改本轮运行时代码，旧 IDE 中 R5 的 `commands.json` 保持不变。

下一步：在独立训练轨迹上强化边缘误差尾部和双 Gap 几何顺序约束，并新增独立几何/种子的最终验收集；继续 P2，不启用 TTBE 控制。最新 850 作为后续离线优化起点，750 用于零身份几何错位对照，已准入 Reactive model_675 保持原样。
