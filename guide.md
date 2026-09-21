# Go2 Leap 教师策略重新蒸馏学生策略指导手册

更新时间：2026-08-03  
项目目录：`/home/rx03118/IsaacGym_Preview_4_Package/parkour`  
训练任务：`go2_leap_distill_v1`

本手册给出一条从教师 `model_22000.pt` 重新开始、生成全新学生 run 的完整路线：

```text
教师检查与准入
  -> 重新采集教师成功轨迹（也可以复用已验证数据）
  -> teacher-to-student 初始行为克隆
  -> Isaac Gym 闭环评测与选 checkpoint
  -> 学生执行、教师标注的 DAgger 采集
  -> 混合数据离线续训
  -> 多 seed 正式验收
  -> TorchScript / ONNX 导出
  -> MuJoCo 可视化验证
```

教师仍然使用：

```text
/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt
```

该教师读取仿真中的特权高度测量；学生读取前向深度图和本体感知。最终学生不需要
教师 checkpoint，也不读取特权地形高度。

---

## 0. 开始前必须理解的四条规则

### 规则 1：第一次 teacher → student 不得关闭 checkpoint manipulator

第一次训练从教师 `model_22000.pt` 热启动。教师高度图编码器和学生深度 CNN 结构
不同，因此必须使用配置中的：

```text
ckpt_manipulator = replace_encoder0
```

它会保留教师中结构兼容的估计器、GRU 和 actor 权重，同时为学生创建新的深度 CNN。
第一次训练命令中不要加入 `--disable_ckpt_manipulator`。

### 规则 2：后续 student → student 必须关闭 checkpoint manipulator

完成初始行为克隆后，学生已经有训练过的深度 CNN。DAgger 续训时必须加入：

```text
--disable_ckpt_manipulator
```

否则恢复学生 checkpoint 时可能再次替换视觉编码器，破坏已经学到的视觉能力。

### 规则 3：DAgger 数据不能只保留成功轨迹

初始教师数据只保留成功轨迹；DAgger 则必须覆盖学生失败和恢复状态。因此运行
`collect.py` 时不要添加 `--success_traj_only`。推荐：

```text
teacher_prob = 0.0
action_std = 0.0
```

即学生确定性执行、教师对每一帧提供监督动作标签。

### 规则 4：不要用训练 loss 代替闭环成功率

每 200 iteration 保存一个 checkpoint。必须在 Isaac Gym 中按相同 seed、相同
沟宽范围评测后再选模型。最后一个 checkpoint 不一定最好。

---

## 1. 初始化环境和本轮路径

每次打开新终端，先执行：

```bash
cd /home/rx03118/IsaacGym_Preview_4_Package/parkour
conda activate parkour

export LEAP_PROJECT_ROOT=/home/rx03118/IsaacGym_Preview_4_Package/parkour
export LEAP_TEACHER_RUN=$LEAP_PROJECT_ROOT/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap
export LEAP_TEACHER_CKPT=$LEAP_TEACHER_RUN/model_22000.pt
export LEAP_DISTILL_LOG=$LEAP_PROJECT_ROOT/legged_gym/logs/distill_leap_go2_v1
export LEAP_RERUN_TAG=teacher22000_rerun_20260803
export LEAP_NEW_TEACHER_DATA=$LEAP_PROJECT_ROOT/legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success_rerun_20260803
export LEAP_EXISTING_TEACHER_DATA=$LEAP_PROJECT_ROOT/legged_gym/logs/go2_leap_distill_trajs_v1/teacher_model_22000_success
```

意义：统一后续命令使用的绝对路径，并用新的 tag 隔离本轮数据和日志，不覆盖历史
`model_25000.pt`。如果同名新目录已经存在，又想从零采集，请修改
`LEAP_RERUN_TAG` 和 `LEAP_NEW_TEACHER_DATA`，不要删除旧结果。

检查环境、磁盘、GPU 和关键文件：

```bash
python --version
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
nvidia-smi
df -h "$LEAP_PROJECT_ROOT"
test -f "$LEAP_TEACHER_CKPT" && echo "teacher checkpoint OK"
test -f "$LEAP_PROJECT_ROOT/legged_gym/legged_gym/envs/go2/1_go2_leap_distill_config.py" && echo "task config OK"
test -f "$LEAP_PROJECT_ROOT/legged_gym/legged_gym/scripts/1_play.py" && echo "evaluator OK"
```

本机是 8 GB RTX 4060 Ti。推荐：教师采集最多先用 64 个环境，DAgger 采集先用
16 个环境，离线训练先用 32 个环境。若显存不足，优先降低 `--num_envs`。

---

## 2. 固定并核验教师 checkpoint

执行：

```bash
sha256sum "$LEAP_TEACHER_CKPT"
```

当前正确输出应为：

```text
4c8a331b6cd233b6acb4b00b3ddfca28ad6bcd1af8bbcf72ca2531e5b2f51f43
```

意义：确保重新训练使用的教师与之前验收、采集数据时的教师完全相同。只比较文件名
不够，同名 checkpoint 也可能被替换。

如果哈希不同，先停止后续流程，确认教师文件来源；不要把不同权重生成的数据混入
同一个数据目录。

---

## 3. 教师策略准入评测

### 3.1 GUI 检查教师确实会 leap

```bash
python legged_gym/legged_gym/scripts/1_play.py   --task go2_leap   --checkpoint_path /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt   --num_envs 1   --episodes 20   --episode_length 8   --command_velocity 1.65   --seed 11   --disable_perlin   --disable_initial_state_randomization   --slow 0.01
```

意义：先确认 checkpoint、教师网络结构和真实物理沟槽正常，防止在错误教师或被填平
的沟槽上采集数小时数据。教师使用高度特权观测，因此这里不会显示学生深度输入。

### 3.2 nominal 定量检查

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap \
  --checkpoint_path /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt \
  --headless \
  --num_envs 32 \
  --episodes 200 \
  --episode_length 8 \
  --command_velocity 1.65 \
  --seed 11 \
  --nominal \
  --no_plots \
  --output_dir "/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/retrain_admission/nominal_seed11"
```

意义：在固定动力学、固定初始状态、关闭传感器延迟和 Perlin 的条件下检查教师基本
技能。若 nominal 都无法稳定跨越，不应继续蒸馏。

### 3.3 与目标蒸馏分布更接近的平地物理检查

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap \
  --checkpoint_path "$LEAP_TEACHER_CKPT" \
  --headless \
  --num_envs 32 \
  --episodes 200 \
  --episode_length 8 \
  --command_velocity 1.65 \
  --seed 21 \
  --disable_perlin \
  --disable_initial_state_randomization \
  --no_plots \
  --output_dir "$LEAP_TEACHER_RUN/retrain_admission/flat_physical_seed21"
```

意义：保留动力学随机化，但固定原教师配置中过宽的初始 yaw 分布。蒸馏任务本身把
初始 yaw 限制在约 ±0.1 rad，因此这一结果比直接使用原教师任务的 `[-pi, pi]`
reset yaw 更接近学生实际训练条件。

准入建议：nominal 接近 100%，平地物理检查不低于 80%，且各沟宽分桶没有明显为
0。若不通过，先解决教师/地形/初始状态问题。

---

## 4. 选择教师数据路线

有两条可用路线。

### 路线 A：复用已经验证的数据（推荐，节省时间）

已有数据：

```text
2023 条教师成功轨迹
219924 帧
教师采集成功率 97.03%
约 955 MB
教师 SHA256 与当前 model_22000.pt 一致
```

执行：

```bash
export LEAP_TEACHER_DATA=$LEAP_EXISTING_TEACHER_DATA
```

意义：教师没有变化时，重新采集同分布轨迹不会自动提高学生能力。复用数据可以直接
从初始行为克隆开始，同时仍然会生成全新的学生 run。

### 路线 B：重新采集一套全新教师成功轨迹

若目的是完整复现实验、验证采集器或更换随机 seed，则执行下一节。采完后设置：

```bash
export LEAP_TEACHER_DATA=$LEAP_NEW_TEACHER_DATA
```

不要把新轨迹直接写入已有 `teacher_model_22000_success`，否则无法区分两次实验。

---

## 5. 重新采集教师成功轨迹（路线 B）

### 5.1 正式采集

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$LEAP_TEACHER_CKPT" \
  --headless \
  --num_envs 64 \
  --target_trajectories 2000 \
  --max_attempts 4000 \
  --min_success_rate 0.80 \
  --episode_length 8 \
  --rollout_length 64 \
  --obstacle_bin_width 0.1 \
  --seed 42 \
  --output_dir "$LEAP_NEW_TEACHER_DATA"
```

意义：在 `go2_leap_distill_v1` 环境中执行教师确定性动作，同时保存学生可用的
3120 维观测、教师动作标签和 279 维特权观测；只保留显式成功的完整回合。脚本会
自动记录教师路径、SHA256、沟宽分桶、尝试数和失败数。

如果 64 环境 OOM，保留同一输出目录并改用 32 环境续采：

```bash
python legged_gym/legged_gym/scripts/1_collect.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$LEAP_TEACHER_CKPT" \
  --headless \
  --num_envs 32 \
  --target_trajectories 2000 \
  --max_attempts 4000 \
  --min_success_rate 0.80 \
  --episode_length 8 \
  --rollout_length 64 \
  --seed 42 \
  --output_dir "$LEAP_NEW_TEACHER_DATA"
```

`1_collect.py` 支持在同一目录续采，并会清理空目录和当前未完成轨迹。不要同时启动
两个进程写同一个数据目录。

### 5.2 检查采集结果

```bash
export LEAP_TEACHER_DATA=$LEAP_NEW_TEACHER_DATA

LEAP_DATASET_TO_CHECK="$LEAP_TEACHER_DATA" python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["LEAP_DATASET_TO_CHECK"])
metadata = json.loads((root / "metadata.json").read_text())
trajectories = [p for p in root.glob("trajectory_*") if p.is_dir()]
empty = [str(p) for p in trajectories if not list(p.glob("traj_*.pickle"))]

print("dataset:", root)
print("metadata total_trajectories:", metadata.get("total_trajectories"))
print("metadata total_timesteps:", metadata.get("total_timesteps"))
print("attempted:", metadata.get("attempted_trajectories"))
print("successful:", metadata.get("successful_trajectories"))
print("failed:", metadata.get("failed_trajectories"))
print("success_rate:", metadata.get("success_rate"))
print("actual trajectory dirs:", len(trajectories))
print("empty trajectory dirs:", len(empty))
print("obs_segments:", metadata.get("obs_segments"))
print("teacher sha256:", metadata.get("teacher_checkpoint_sha256"))

assert not empty, empty[:10]
assert metadata["teacher_checkpoint_sha256"] == "4c8a331b6cd233b6acb4b00b3ddfca28ad6bcd1af8bbcf72ca2531e5b2f51f43"
assert metadata["obs_segments"]["forward_depth"] == [1, 48, 64]
assert metadata.get("successful_trajectories", metadata.get("total_trajectories")) >= 2000
print("DATASET CHECK PASSED")
PY
```

意义：训练前检查轨迹数、空目录、学生观测布局和教师哈希。任何 assertion 失败都应
先处理数据，不要让 `RolloutDataset` 静默读取错误目录。

可任选一个 pickle 查看深度和字段：

```bash
export LEAP_SAMPLE_PICKLE=$(find "$LEAP_TEACHER_DATA" -type f -name 'traj_*.pickle' | sort | head -n 1)
python legged_gym/legged_gym/scripts/visualize_rollout_pickle.py \
  --pickle "$LEAP_SAMPLE_PICKLE"
```

---

## 6. 初始 teacher → student 行为克隆

### 6.1 启动全新的初始学生训练

先确认本终端已经选择了教师数据：

```bash
echo "$LEAP_TEACHER_DATA"
test -f "$LEAP_TEACHER_DATA/metadata.json" && echo "teacher dataset OK"
```

然后执行：

```bash
export LEAP_BC_RUN_NAME=${LEAP_RERUN_TAG}_bc01

python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --offline_dataset_only \
  --num_envs 32 \
  --resume \
  --load_run "$LEAP_TEACHER_RUN" \
  --checkpoint 22000 \
  --max_iterations 1200 \
  --run_name "$LEAP_BC_RUN_NAME" \
  --dataset_dir "$LEAP_TEACHER_DATA" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --distill_target mse_sum \
  --num_mini_batches 2 \
  --num_learning_epochs 2 \
  --learning_rate 3e-4 \
  --seed 1
```

这一步不要添加 `--disable_ckpt_manipulator`。

意义：

- 从教师 `model_22000.pt` 加载结构兼容的非视觉模块；
- 用全新深度 CNN 替换教师高度编码器；
- 用教师成功轨迹监督学生动作和线速度估计；
- `--offline_dataset_only` 不创建 PhysX、地形和相机，只从磁盘训练；
- `--start_at_trajectory_beginning` 保证 GRU 从真实 reset 历史开始；
- 32 环境 × 32 step = 每 iteration 读取 1024 帧；
- 1200 是在 22000 之后新增的 iteration，最终编号约为 `model_23200.pt`；
- 每 200 iteration 会产生一个候选模型。

`max_iterations` 是“本次再训练多少 iteration”，不是最终 checkpoint 编号。

### 6.2 找到新 BC run

训练启动后或完成后执行：

```bash
find "$LEAP_DISTILL_LOG" -maxdepth 1 -type d \
  -name "*${LEAP_BC_RUN_NAME}" -printf '%T@ %p\n' | sort -nr | head -n 1
```

自动取得最新匹配 run：

```bash
export LEAP_BC_RUN="$(find "$LEAP_DISTILL_LOG" -maxdepth 1 -type d \
  -name "*${LEAP_BC_RUN_NAME}" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
echo "$LEAP_BC_RUN"
test -f "$LEAP_BC_RUN/config.json" && echo "BC run OK"
ls -lh "$LEAP_BC_RUN"/model_*.pt
```

意义：所有后续评测和 DAgger 都必须明确绑定这次新 run，避免误用旧
`Aug03_14-37-46.../model_25000.pt`。

### 6.3 查看训练日志

```bash
tensorboard --logdir "$LEAP_DISTILL_LOG" --port 6006
```

浏览器打开 `http://127.0.0.1:6006`。主要观察蒸馏动作损失、速度估计误差、学习率、
显存和是否出现持续 NaN/Inf。单次 `torch.load` FutureWarning 不是训练失败。

---

## 7. 初始 BC checkpoint 闭环筛选

### 7.1 快速筛选所有候选

```bash
export LEAP_BC_EVAL=$LEAP_BC_RUN/quick_eval_seed21

for LEAP_ITER in $(seq 22200 200 23200); do
  if test -f "$LEAP_BC_RUN/model_${LEAP_ITER}.pt"; then
    python legged_gym/legged_gym/scripts/1_play.py \
      --task go2_leap_distill_v1 \
      --checkpoint_path "$LEAP_BC_RUN/model_${LEAP_ITER}.pt" \
      --headless \
      --num_envs 8 \
      --episodes 32 \
      --episode_length 8 \
      --command_velocity 1.65 \
      --seed 21 \
      --disable_perlin \
      --no_plots \
      --output_dir "$LEAP_BC_EVAL/model_${LEAP_ITER}"
  fi
done

python legged_gym/legged_gym/scripts/summarize_leap_evaluations.py \
  "$LEAP_BC_EVAL" \
  --output "$LEAP_BC_EVAL/aggregate.json"
```

意义：以完全相同的物理沟槽、seed 和速度比较各 checkpoint。初始 BC 的主要目标是
让学生能够看到沟槽并产生基本 leap；它不一定立刻达到最终成功率。

选择时同时看：

- 总成功率；
- 0.6～0.8 m 宽沟分桶；
- 是否在到沟前摔倒；
- 动作、关节速度和力矩是否异常；
- 不能只选训练 loss 最低或编号最大的模型。

### 7.2 GUI 查看所选 BC 学生的深度输入

先填写选择结果：

```bash
export LEAP_BEST_BC_ITER=23200
```

上面的 `23200` 只是示例，必须替换为实际快速评测最好的编号。

然后执行：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$LEAP_BC_RUN/model_${LEAP_BEST_BC_ITER}.pt" \
  --num_envs 1 \
  --episodes 20 \
  --episode_length 8 \
  --command_velocity 1.65 \
  --seed 21 \
  --disable_perlin \
  --show_depth \
  --slow 0.01
```

意义：确认正在执行的是学生网络，并检查送入策略的延迟、裁剪、缩放后 48×64 深度
图是否能看见沟槽。学生只走路不 leap 时，先检查真实地形和深度输入，再决定是否
增加训练 iteration。

### 7.3 为 DAgger 创建只含所选 checkpoint 的目录

`collect.py` 会自动加载给定 run 中编号最大的 `model_<int>.pt`，不会按
`--checkpoint` 选择较早模型。为避免它误用最后模型，建议建立一个仅含所选模型和
配置的目录：

```bash
export LEAP_BC_SELECTED_RUN=$LEAP_DISTILL_LOG/selected_${LEAP_BC_RUN_NAME}_model_${LEAP_BEST_BC_ITER}

mkdir "$LEAP_BC_SELECTED_RUN"
cp "$LEAP_BC_RUN/config.json" "$LEAP_BC_SELECTED_RUN/config.json"
cp "$LEAP_BC_RUN/model_${LEAP_BEST_BC_ITER}.pt" "$LEAP_BC_SELECTED_RUN/model_${LEAP_BEST_BC_ITER}.pt"

ls -lh "$LEAP_BC_SELECTED_RUN"
```

`mkdir` 如果提示目录已存在，请换一个新目录名，不要直接覆盖。意义：确保 DAgger
执行策略就是刚刚通过闭环比较选出的学生，而不是目录中编号更大的另一个模型。

---

## 8. 第一轮 DAgger：学生执行、教师标注

### 8.1 采集 DAgger 数据

```bash
export LEAP_DAGGER1_ROOT=$LEAP_PROJECT_ROOT/legged_gym/logs/go2_leap_dagger_rerun01_${LEAP_RERUN_TAG}

python legged_gym/legged_gym/scripts/collect.py \
  --task go2_leap_distill_v1 \
  --headless \
  --num_envs 16 \
  --load_run "$LEAP_BC_SELECTED_RUN" \
  --teacher_prob 0.0 \
  --action_std 0.0 \
  --disable_perlin \
  --target_trajectories 500 \
  --seed 31 \
  --output_dir "$LEAP_DAGGER1_ROOT"
```

不要添加 `--success_traj_only`。

意义：机器人实际执行学生的确定性动作，因此会进入学生自己的失败分布；同一时刻的
教师读取特权高度观测并保存纯教师动作标签。这些到沟前、掉沟、提前起跳、落地失败
和恢复状态正是静态 BC 数据缺少的内容。

命令启动日志应包含：

```text
Setting seed: 31
Training policy iteration: <LEAP_BEST_BC_ITER>
```

如果 training policy iteration 不等于所选 BC checkpoint，立即停止并检查
`LEAP_BC_SELECTED_RUN`。

### 8.2 找到实际 DAgger 数据子目录

`collect.py` 会在 root 下创建带时间戳的子目录。执行：

```bash
find "$LEAP_DAGGER1_ROOT" -mindepth 2 -maxdepth 2 \
  -name metadata.json -printf '%T@ %h\n' | sort -nr | head -n 1
```

自动取得最新的 DAgger 数据子目录：

```bash
export LEAP_DAGGER1_DATA="$(find "$LEAP_DAGGER1_ROOT" -mindepth 2 -maxdepth 2 \
  -name metadata.json -printf '%T@ %h\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
echo "$LEAP_DAGGER1_DATA"
test -f "$LEAP_DAGGER1_DATA/metadata.json" && echo "DAgger-1 dataset OK"
```

### 8.3 检查 DAgger 元数据

```bash
LEAP_DATASET_TO_CHECK="$LEAP_DAGGER1_DATA" python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["LEAP_DATASET_TO_CHECK"])
metadata = json.loads((root / "metadata.json").read_text())
trajectories = [p for p in root.glob("trajectory_*") if p.is_dir()]
pickles = list(root.glob("trajectory_*/traj_*.pickle"))
empty = [p for p in trajectories if not list(p.glob("traj_*.pickle"))]

print("dataset:", root)
print("trajectory dirs:", len(trajectories))
print("pickle chunks:", len(pickles))
print("empty dirs:", len(empty))
print("metadata total trajectories:", metadata.get("total_trajectories"))
print("metadata total timesteps:", metadata.get("total_timesteps"))
print("training policy:", metadata.get("training_policy_logdir"))
print("teacher probability:", metadata.get("teacher_act_prob"))
print("teacher blend:", metadata.get("teacher_action_blend"))
print("action std:", metadata.get("action_sample_std"))
print("obs segments:", metadata.get("obs_segments"))

assert not empty, [str(p) for p in empty[:10]]
assert metadata["obs_segments"]["forward_depth"] == [1, 48, 64]
assert len(trajectories) >= 500
print("DAGGER DATASET CHECK PASSED")
PY
```

意义：确认数据确实来自所选学生、深度布局正确并且没有空轨迹。失败轨迹是正常且有
价值的；空目录、损坏 pickle 或错误观测维度才是不合格数据。

---

## 9. 第一轮 DAgger 混合离线续训

### 9.1 开始 student → student 续训

```bash
export LEAP_DAGGER1_TRAIN_NAME=${LEAP_RERUN_TAG}_dagger01_from${LEAP_BEST_BC_ITER}

python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --offline_dataset_only \
  --num_envs 32 \
  --resume \
  --load_run "$LEAP_BC_SELECTED_RUN" \
  --checkpoint "$LEAP_BEST_BC_ITER" \
  --max_iterations 800 \
  --run_name "$LEAP_DAGGER1_TRAIN_NAME" \
  --learning_rate 1e-4 \
  --disable_ckpt_manipulator \
  --dataset_dir "$LEAP_TEACHER_DATA" \
  --dataset_dir "$LEAP_DAGGER1_DATA" \
  --dataset_dir "$LEAP_DAGGER1_DATA" \
  --dataset_dir "$LEAP_DAGGER1_DATA" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --distill_target mse_sum \
  --num_mini_batches 2 \
  --num_learning_epochs 2 \
  --seed 1
```

这一步必须包含 `--disable_ckpt_manipulator`。

意义：

- 从已选学生恢复，保留已经训练好的深度 CNN；
- 教师成功数据提供正常 leap 锚点，防止 DAgger 后遗忘；
- DAgger 数据重复三次，使学生失败状态与约 22 万帧教师数据大致平衡；
- 学习率从初始 BC 的 `3e-4` 降为 `1e-4`，减少循环视觉策略灾难性漂移；
- 800 iteration 会从所选 checkpoint 编号继续增加，并每 200 保存一次候选。

重复 `--dataset_dir` 是有意的采样加权，不是复制磁盘数据。

### 9.2 找到 DAgger 训练 run

```bash
find "$LEAP_DISTILL_LOG" -maxdepth 1 -type d \
  -name "*${LEAP_DAGGER1_TRAIN_NAME}" -printf '%T@ %p\n' | sort -nr | head -n 1
```

自动取得最新训练 run：

```bash
export LEAP_DAGGER1_RUN="$(find "$LEAP_DISTILL_LOG" -maxdepth 1 -type d \
  -name "*${LEAP_DAGGER1_TRAIN_NAME}" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
echo "$LEAP_DAGGER1_RUN"
test -f "$LEAP_DAGGER1_RUN/config.json" && echo "DAgger-1 training run OK"
ls -lh "$LEAP_DAGGER1_RUN"/model_*.pt
```

---

## 10. DAgger checkpoint 筛选与正式多 seed 评测

### 10.1 快速筛选新增 checkpoint

先查看实际编号：

```bash
find "$LEAP_DAGGER1_RUN" -maxdepth 1 -type f -name 'model_*.pt' -printf '%f\n' | sort -V
```

对每个新增 checkpoint 执行同一条命令。下面以 `24000` 为示例，必须替换：

```bash
export LEAP_CANDIDATE_ITER=24000

python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$LEAP_DAGGER1_RUN/model_${LEAP_CANDIDATE_ITER}.pt" \
  --headless \
  --num_envs 8 \
  --episodes 64 \
  --episode_length 8 \
  --command_velocity 1.65 \
  --seed 21 \
  --disable_perlin \
  --no_plots \
  --output_dir "$LEAP_DAGGER1_RUN/quick_eval/model_${LEAP_CANDIDATE_ITER}_seed21"
```

意义：先用较少回合排除明显退化模型，再对最好的 1～2 个候选做正式多 seed 评测。

### 10.2 正式评测所选学生

填写最终候选：

```bash
export LEAP_FINAL_ITER=24000
export LEAP_FINAL_CKPT=$LEAP_DAGGER1_RUN/model_${LEAP_FINAL_ITER}.pt
export LEAP_FORMAL_EVAL=$LEAP_DAGGER1_RUN/formal_eval_model_${LEAP_FINAL_ITER}
```

执行 seeds 21/22/23，每个 120 回合：

```bash
for LEAP_SEED in 21 22 23; do
  python legged_gym/legged_gym/scripts/1_play.py \
    --task go2_leap_distill_v1 \
    --checkpoint_path "$LEAP_FINAL_CKPT" \
    --headless \
    --num_envs 8 \
    --episodes 120 \
    --episode_length 8 \
    --command_velocity 1.65 \
    --seed "$LEAP_SEED" \
    --disable_perlin \
    --no_plots \
    --output_dir "$LEAP_FORMAL_EVAL/seed_${LEAP_SEED}"
done

python legged_gym/legged_gym/scripts/summarize_leap_evaluations.py \
  "$LEAP_FORMAL_EVAL" \
  --output "$LEAP_FORMAL_EVAL/aggregate.json"
```

意义：降低单个 seed 偶然性的影响，并同时检查各 0.1 m 沟宽分桶。

验收建议：

| 阶段 | 最低要求 |
|---|---|
| 初始 BC 可进入 DAgger | 能产生真实 leap，闭环成功率明显大于 0，深度输入正常 |
| 当前阶段目标 | seeds 21/22/23 聚合成功率至少 60% |
| 稳健 DAgger 目标 | 至少 3 seeds、总成功率至少 80%、最差沟宽分桶至少 70% |
| MuJoCo 候选 | 至少 5 seeds、总成功率至少 90%、最差分桶至少 85% |
| 实机候选 | 2000 回合以上、总成功率至少 92%、最差分桶至少 88%，并完成安全验收 |

之前的 `model_25000.pt` 在修正后的物理沟槽上为 229/360 = 63.61%，可作为本次
重新训练的对照基线，但不能混入新 run 的选模统计。

---

## 11. 如果第一轮 DAgger 仍未达到目标

不要直接在同一批数据上无限续训。按以下顺序做第二轮：

1. 把第一轮最佳 checkpoint 单独复制到只含一个模型的 selected run；
2. 用它执行新的 DAgger，换 seed 32；
3. 收集当前学生仍会进入的新失败状态；
4. 用 `teacher x1 + DAgger1 x1 + DAgger2 x3` 续训；
5. 重新筛选 checkpoint 和运行相同多 seed 评测。

### 11.1 创建第一轮最佳 selected run

```bash
export LEAP_SELECTED1_RUN=$LEAP_DISTILL_LOG/selected_${LEAP_DAGGER1_TRAIN_NAME}_model_${LEAP_FINAL_ITER}
mkdir "$LEAP_SELECTED1_RUN"
cp "$LEAP_DAGGER1_RUN/config.json" "$LEAP_SELECTED1_RUN/config.json"
cp "$LEAP_FINAL_CKPT" "$LEAP_SELECTED1_RUN/model_${LEAP_FINAL_ITER}.pt"
```

### 11.2 第二轮 DAgger 采集

```bash
export LEAP_DAGGER2_ROOT=$LEAP_PROJECT_ROOT/legged_gym/logs/go2_leap_dagger_rerun02_${LEAP_RERUN_TAG}

python legged_gym/legged_gym/scripts/collect.py \
  --task go2_leap_distill_v1 \
  --headless \
  --num_envs 16 \
  --load_run "$LEAP_SELECTED1_RUN" \
  --teacher_prob 0.0 \
  --action_std 0.0 \
  --disable_perlin \
  --target_trajectories 500 \
  --seed 32 \
  --output_dir "$LEAP_DAGGER2_ROOT"
```

自动取得第二轮时间戳数据子目录：

```bash
export LEAP_DAGGER2_DATA="$(find "$LEAP_DAGGER2_ROOT" -mindepth 2 -maxdepth 2 \
  -name metadata.json -printf '%T@ %h\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
echo "$LEAP_DAGGER2_DATA"
test -f "$LEAP_DAGGER2_DATA/metadata.json" && echo "DAgger-2 dataset OK"
```

### 11.3 第二轮混合续训

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --offline_dataset_only \
  --num_envs 32 \
  --resume \
  --load_run "$LEAP_SELECTED1_RUN" \
  --checkpoint "$LEAP_FINAL_ITER" \
  --max_iterations 800 \
  --run_name "${LEAP_RERUN_TAG}_dagger02_from${LEAP_FINAL_ITER}" \
  --learning_rate 1e-4 \
  --disable_ckpt_manipulator \
  --dataset_dir "$LEAP_TEACHER_DATA" \
  --dataset_dir "$LEAP_DAGGER1_DATA" \
  --dataset_dir "$LEAP_DAGGER2_DATA" \
  --dataset_dir "$LEAP_DAGGER2_DATA" \
  --dataset_dir "$LEAP_DAGGER2_DATA" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --distill_target mse_sum \
  --num_mini_batches 2 \
  --num_learning_epochs 2 \
  --seed 1
```

若纯学生执行始终在到沟前立即倒地、无法覆盖有意义的接近沟边状态，可以单独采一批
平滑引导数据，将采集命令中的参数改为：

```text
--teacher_prob 0.0 --teacher_blend 0.20 --action_std 0.0
```

这表示实际执行动作中混入 20% 教师动作，标签仍为纯教师动作。引导数据必须使用
独立输出目录，不能与纯学生数据混写。先尝试纯学生 DAgger，只有状态覆盖确实不足时
再使用 blend。

---

## 12. 中断后如何安全续训

假设初始 BC 已经生成 `model_22800.pt`，希望再训练 400 iteration：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task go2_leap_distill_v1 \
  --headless \
  --offline_dataset_only \
  --num_envs 32 \
  --resume \
  --load_run "$LEAP_BC_RUN" \
  --checkpoint 22800 \
  --max_iterations 400 \
  --run_name "${LEAP_RERUN_TAG}_bc_resume_from22800" \
  --learning_rate 3e-4 \
  --disable_ckpt_manipulator \
  --dataset_dir "$LEAP_TEACHER_DATA" \
  --keep_latest_n_trajs 0 \
  --start_at_trajectory_beginning \
  --distill_target mse_sum \
  --num_mini_batches 2 \
  --num_learning_epochs 2
```

意义：只在第一次从教师加载时使用 `replace_encoder0`。哪怕仍处于“BC 阶段”，只要
恢复对象已经是学生 checkpoint，就必须加 `--disable_ckpt_manipulator`。

---

## 13. 最终学生 GUI 检查：四个沟槽与深度图

只有正式单沟评测通过后，再做多沟槽定性检查：

```bash
python legged_gym/legged_gym/scripts/1_play.py \
  --task go2_leap_distill_v1 \
  --checkpoint_path "$LEAP_FINAL_CKPT" \
  --num_envs 1 \
  --num_gaps 4 \
  --episodes 20 \
  --episode_length 15 \
  --command_velocity 1.65 \
  --seed 22 \
  --disable_perlin \
  --show_depth
```

意义：检查学生在连续障碍下是否会重复触发 leap，并观察准确送入网络的深度图。
`--num_gaps 4` 是比训练单沟更困难的分布，GUI 中偶然成功不能替代正式统计。

沟槽上的绿色/青色线是调试绘制；当前 `1_play.py` 已关闭
`draw_virtual_terrain`。若再次出现，检查是否有其他脚本重新启用了该配置。

---

## 14. 导出 TorchScript 和 ONNX

先确保：

```bash
test -f "$LEAP_FINAL_CKPT" && echo "final checkpoint OK"
```

### 14.1 TorchScript

```bash
python legged_gym/legged_gym/scripts/export_leap_student.py \
  --checkpoint "$LEAP_FINAL_CKPT"
```

默认生成：

```text
model_<iteration>_leap_student_jit.pt
model_<iteration>_leap_student_jit.metadata.json
```

意义：得到包含深度 CNN、速度估计 GRU、actor GRU 和 actor MLP 的自包含策略。
每次机器人/episode reset 必须调用 `model.reset()`。

### 14.2 ONNX

```bash
python legged_gym/legged_gym/scripts/2_play.py \
  --checkpoint "$LEAP_FINAL_CKPT"
```

默认生成：

```text
model_<iteration>_leap_student.onnx
model_<iteration>_leap_student.metadata.json
```

意义：导出适合部署的显式循环状态接口。每个 20 ms 周期都要把
`estimator_hidden_out` 和 `actor_hidden_out` 回灌到下一拍输入；reset 时两者清零。
导出器会运行 PyTorch/ONNX Runtime 数值一致性检查和 ONNX checker。

设置导出路径：

```bash
export LEAP_FINAL_RUN=$(dirname "$LEAP_FINAL_CKPT")
export LEAP_FINAL_ONNX=$LEAP_FINAL_RUN/model_${LEAP_FINAL_ITER}_leap_student.onnx
export LEAP_FINAL_JIT=$LEAP_FINAL_RUN/model_${LEAP_FINAL_ITER}_leap_student_jit.pt
```

---

## 15. MuJoCo 验收

MuJoCo 只在 Isaac Gym 多 seed 结果达标后进行。

### 15.1 单个 0.55 m 沟槽

```bash
python legged_gym/legged_gym/scripts/deploy_leap_student_mujoco.py \
  --policy "$LEAP_FINAL_ONNX" \
  --gap_start 2.4 \
  --num_gaps 1 \
  --gap_width 0.55 \
  --gap_depth 0.60 \
  --command_velocity 1.65 \
  --added_base_mass 0.0 \
  --duration 8 \
  --viewer \
  --realtime \
  --show_depth \
  --keep_viewer_open
```

意义：验证新学生 ONNX 的观测组装、相机、延迟、GRU 状态和 PD 控制完整链路。
终端最终 JSON 应显示 `policy_backend: onnxruntime`，并根据 `reason` 判断通过或失败。

### 15.2 四个 0.32 m 沟槽循环

```bash
python legged_gym/legged_gym/scripts/deploy_leap_student_mujoco.py \
  --policy "$LEAP_FINAL_ONNX" \
  --gap_start 2.4 \
  --num_gaps 4 \
  --gap_spacing 2.4 \
  --gap_width 0.32 \
  --gap_depth 0.60 \
  --command_velocity 1.65 \
  --added_base_mass 0.0 \
  --duration 0 \
  --loop \
  --viewer \
  --realtime \
  --show_depth
```

意义：所有沟槽通过并稳定落地后，脚本会同时复位机器人、两个 GRU、上一拍动作、
深度历史和本体历史，然后重新从起点开始。关闭窗口或 Ctrl+C 结束。

旧 `model_25000` 已验证单沟 0.55 m 和四沟 0.32 m；重新训练的新学生必须重新验收，
不能继承旧模型的 MuJoCo 结论。四个 0.55 m 目前不是已验证基准。

---

## 16. 常见问题

### 16.1 `torch.load` FutureWarning

这是 PyTorch 对未来 `weights_only` 默认值的提示。对确认来源可信的本地 checkpoint，
它不会阻止当前训练，也不是程序卡住。

### 16.2 训练启动后提示加载教师 model_22000

第一次 BC 这是正确行为。日志还应出现 `Replacing encoder.0 weights with untrained
weights`，表示用学生深度 CNN 替换教师高度编码器。

### 16.3 DAgger 续训又出现 replacing encoder

这是错误信号，说明漏了 `--disable_ckpt_manipulator`。停止该轮，重新从未受影响的
学生 checkpoint 启动。

### 16.4 `RolloutDataset` 等待 15 分钟

通常表示 `keep_latest_n_trajs` 大于实际轨迹数或数据路径错误。确认命令包含：

```text
--keep_latest_n_trajs 0
```

并检查每个 `--dataset_dir` 下存在 `metadata.json` 和 `trajectory_*`。

### 16.5 CUDA OOM

- 教师采集：64 降到 32；
- DAgger 采集：16 降到 8；
- 离线训练：32 降到 24 或 16，并同步合理降低 `--num_mini_batches`；
- 确认没有其他训练、采集或 viewer 进程占用 GPU；
- 不要并行启动 Isaac Gym 相机采集和视觉网络训练。

### 16.6 学生只走路、不 leap

按顺序检查：

1. `1_play.py` 是否读取修复后的真实物理沟槽；
2. GUI 深度图中是否能看到沟槽；
3. checkpoint 是否来自新学生 run，而非教师或错误旧 run；
4. 初始 BC 是否使用正确教师数据和 `replace_encoder0`；
5. DAgger 是否由学生执行并保存失败状态；
6. 不要通过无限重复静态教师数据解决闭环 covariate shift。

### 16.7 MuJoCo 直走但不起跳

先确认使用当前 `deploy_leap_student_mujoco.py`。该脚本已经修复基座角速度坐标系、
50 Hz 离散深度历史、10 Hz 深度刷新和本体延迟。然后检查新 ONNX 的 Isaac Gym
结果；新学生本身能力不足时，MuJoCo 时序修复也不会自动产生 leap。

### 16.8 shell 命令被粘贴成 `1e-4s` 或出现 `\\n`

正确写法是：

```text
--learning_rate 1e-4
```

每行结尾的反斜杠 `\` 后面不能再有空格或其他字符。建议一次复制一个完整代码块。

---

## 17. 每一阶段的产物与通过条件

| 阶段 | 产物 | 通过后才能做什么 |
|---|---|---|
| 教师准入 | teacher `summary.json` | 采集教师数据 |
| 教师采集 | success-only 数据集和 `metadata.json` | 初始 BC |
| 初始 BC | 新学生 run、多个 checkpoint | 第一轮 DAgger |
| DAgger 采集 | 包含学生失败状态的数据 | 混合离线续训 |
| DAgger 训练 | 新一组学生 checkpoint | 多 seed 正式选模 |
| Isaac 正式验收 | 3+ seeds 汇总和沟宽分桶 | 导出/进入 MuJoCo |
| ONNX 导出 | `.onnx` 和 `.metadata.json` | 部署运行时集成 |
| MuJoCo 验收 | JSON 结果、深度可视化 | 继续做实机安全集成 |

最短推荐路线：如果教师文件哈希不变，执行第 1～4 节并选择路线 A，然后执行第 6～10
节。若成功率仍不足，再执行第 11 节，不需要重复采集普通教师成功轨迹。
