#!/usr/bin/env python3
"""采集完整且成功的 Go2 障碍赛道示范轨迹，供首轮行为克隆（BC）使用。

采集期间始终执行已验收教师策略输出的确定性动作。学生观测包含带延迟的
本体感知和前向深度图，教师动作标签则由同一时刻的特权高度观测生成。

脚本从 ``--task`` 对应的配置中自动读取教师检查点、数据集目录、成功位置
以及 BarrierTrack 障碍类型，支持 Jump、Leap 和一条赛道包含多个障碍的
混合地形。命令行显式传入的参数优先于任务配置。
"""

from collections import Counter
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path

import numpy as np

# Isaac Gym 要求先于 torch 导入，否则可能出现动态库或 CUDA 初始化冲突。
# 旧版 Isaac Gym 仍会访问已被新版 NumPy 删除的 np.float，提前补上兼容别名。
np.float = np.float32
import isaacgym  # noqa: F401
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args
from legged_gym.utils.helpers import class_to_dict, update_cfg_from_args
from legged_gym.utils.task_registry import task_registry
from rsl_rl.modules import build_actor_critic
from rsl_rl.runners.demonstration import DemonstrationSaver


# BarrierTrack 的两个关键参数由障碍生成函数写入 track_info_map。
# None 表示该槽位没有稳定语义，不参与参数分桶，但原始值仍保留在地形中。
OBSTACLE_PARAMETER_NAMES = {
    "tilt": ("depth_m", "width_m"),
    "crawl": ("depth_m", "height_m"),
    "jump": ("depth_m", "height_m"),
    "leap": ("length_m", "depth_m"),
    "hurdle": ("depth_m", "height_m"),
    "down": ("depth_m", "height_m"),
    "tilted_ramp": ("length_m", "tilt_angle_rad"),
    "slope": ("length_m", "slope_angle_rad"),
    "stairsup": ("step_length_m", "step_height_m"),
    "stairsdown": ("step_length_m", "step_height_m"),
    "discrete_rect": (None, "max_height_m"),
    "slopeup": ("length_m", "slope_angle_rad"),
    "slopedown": ("length_m", "slope_angle_rad"),
    "wave": (None, "amplitude_m"),
}


def file_sha256(path):
    """分块计算文件的 SHA-256，用于记录数据集对应的精确教师权重。"""

    digest = hashlib.sha256()
    with open(path, "rb") as file:
        # 每次读取 1 MiB，避免一次性把大型模型文件载入内存。
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_obstacle_profiles(env):
    """读取每个并行环境当前赛道上的全部障碍及其关键参数。"""

    terrain = env.terrain
    required_attributes = (
        "track_info_map",
        "track_options_id_dict",
    )
    missing = [name for name in required_attributes if not hasattr(terrain, name)]
    if missing:
        raise RuntimeError(
            "The selected task must use BarrierTrack; missing terrain attributes: "
            + ", ".join(missing)
        )

    if hasattr(terrain, "get_compact_gap_geometry"):
        near, far, widths, depths = terrain.get_compact_gap_geometry(
            env.terrain_levels, env.terrain_types
        )
        profiles = []
        for env_index in range(env.num_envs):
            obstacles = []
            for gap_index in range(widths.shape[1]):
                parameters = {
                    "length_m": float(widths[env_index, gap_index].item()),
                    "depth_m": float(depths[env_index, gap_index].item()),
                }
                if gap_index > 0:
                    parameters["platform_before_m"] = float(
                        near[env_index, gap_index].item()
                        - far[env_index, gap_index - 1].item()
                    )
                obstacles.append(
                    {
                        "block_index": 1,
                        "gap_index": gap_index,
                        "type": "leap",
                        "parameters": parameters,
                    }
                )
            profiles.append(obstacles)
        return profiles

    # track_info_map 的最后一维依次为：障碍类型 ID、关键参数 0、关键参数 1。
    track_infos = terrain.track_info_map[
        env.terrain_levels,
        env.terrain_types,
    ]
    if track_infos.shape[-1] < 3:
        raise RuntimeError(
            "BarrierTrack track_info_map must contain an obstacle ID and two parameters"
        )

    id_to_name = {
        int(obstacle_id): obstacle_name
        for obstacle_name, obstacle_id in terrain.track_options_id_dict.items()
    }
    profiles = []
    for env_track_info in track_infos.detach().cpu().numpy():
        obstacles = []
        for block_index, block_info in enumerate(env_track_info):
            obstacle_id = int(round(float(block_info[0])))
            # 第 0 个区块是无障碍的起步区，其类型 ID 为 0。
            if obstacle_id == 0:
                continue

            obstacle_name = id_to_name.get(
                obstacle_id,
                f"unknown_id_{obstacle_id}",
            )
            parameter_names = OBSTACLE_PARAMETER_NAMES.get(
                obstacle_name,
                ("parameter_0", "parameter_1"),
            )
            parameters = {
                parameter_name: float(parameter_value)
                for parameter_name, parameter_value in zip(
                    parameter_names,
                    block_info[1:3],
                )
                if parameter_name is not None
            }
            obstacles.append(
                {
                    "block_index": block_index,
                    "type": obstacle_name,
                    "parameters": parameters,
                }
            )
        profiles.append(obstacles)
    return profiles


def value_bin_name(value, width=0.1):
    """把连续参数划入左闭右开的统计区间，例如 ``[0.50, 0.60)``。"""

    if width <= 0:
        raise ValueError("Bin width must be positive")
    # 向上添加微小偏移，避免 0.6、-0.6 等边界因浮点误差落入前一区间。
    value = float(value)
    lower = math.floor((value + 1.0e-6) / width) * width
    return f"[{lower:.2f}, {lower + width:.2f})"


def obstacle_parameter_bin_keys(profile, width=0.1):
    """生成一条赛道中所有障碍关键参数的可统计分桶键。"""

    for obstacle in profile:
        for parameter_name, value in obstacle["parameters"].items():
            yield (
                f"{obstacle['type']}.{parameter_name}="
                f"{value_bin_name(value, width)}"
            )


def terrain_profile_name(profile):
    """生成赛道障碍组合名称；同一障碍出现多次时保留重复项和顺序。"""

    if not profile:
        return "plane"
    return "+".join(obstacle["type"] for obstacle in profile)


def resolve_teacher_checkpoint(checkpoint_path, train_cfg):
    """优先使用命令行检查点，否则从所选任务的算法配置中读取。"""

    configured_path = getattr(train_cfg.algorithm, "teacher_ac_path", None)
    selected_path = checkpoint_path or configured_path
    if not selected_path:
        raise ValueError(
            "No teacher checkpoint was provided and the selected task has no "
            "algorithm.teacher_ac_path"
        )

    # 兼容部分配置文件使用的 ``{LEGGED_GYM_ROOT_DIR}`` 路径占位符。
    selected_path = str(selected_path).format(
        LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR,
    )
    return Path(selected_path).expanduser().resolve()


class CleanSuccessDemonstrationSaver(DemonstrationSaver):
    """增加尝试次数统计，并能在退出时清理残缺轨迹的示范保存器。"""

    def __init__(
        self,
        *args,
        max_attempts,
        teacher_checkpoint,
        teacher_checkpoint_sha256,
        success_definition,
        terrain_options,
        obstacle_bin_width,
        **kwargs,
    ):
        # 其余通用参数（环境、策略、保存目录等）仍交给父类处理。
        super().__init__(*args, **kwargs)
        # 最多允许执行的回合数，防止成功率太低时无限采集。
        self.max_attempts = max_attempts
        # 把教师文件位置、内容哈希及成功标准写入数据集元数据，便于追溯。
        self.teacher_checkpoint = teacher_checkpoint
        self.teacher_checkpoint_sha256 = teacher_checkpoint_sha256
        self.success_definition = success_definition
        self.terrain_options = list(terrain_options)
        self.obstacle_bin_width = obstacle_bin_width
        # close() 可能由正常流程、finally 和析构函数多次调用，此标志保证幂等。
        self.closed = False

    def init_traj_handlers(self):
        """恢复已有统计，清理空目录，并初始化各环境的轨迹编号。"""

        # 支持在同一输出目录断点续采：先读取上一次落盘的扩展统计字段。
        previous_metadata = {}
        metadata_path = osp.join(self.save_dir, "metadata.json")
        if osp.isfile(metadata_path):
            with open(metadata_path, "r") as file:
                previous_metadata = json.load(file)

        # Isaac Gym 的原生层若崩溃，Python 的 __del__/close 可能没有机会执行。
        # 此处只回收完全空的轨迹目录；包含数据的目录一律不动，避免误删。
        if osp.isdir(self.save_dir):
            for dirname in os.listdir(self.save_dir):
                traj_dir = osp.join(self.save_dir, dirname)
                if (
                    dirname.startswith("trajectory_")
                    and osp.isdir(traj_dir)
                    and not os.listdir(traj_dir)
                ):
                    os.rmdir(traj_dir)

        # 父类会恢复完成轨迹数和总帧数，并为每个并行环境分配轨迹目录。
        super().init_traj_handlers()
        # 兼容旧版 metadata：若没有 attempted_trajectories，则用旧的
        # total_trajectories 作为已尝试回合数。
        self.attempted_trajectories = int(
            previous_metadata.get(
                "attempted_trajectories",
                previous_metadata.get("total_trajectories", 0),
            )
        )
        self.failed_trajectories = int(
            previous_metadata.get("failed_trajectories", 0)
        )
        self.successful_trajectories = int(
            previous_metadata.get(
                "successful_trajectories",
                self.total_traj_completed - self.failed_trajectories,
            )
        )
        self.termination_reasons = Counter(
            previous_metadata.get("termination_reasons", {})
        )
        self.success_obstacle_bins = Counter(
            previous_metadata.get("successful_obstacle_parameter_bins", {})
        )
        self.attempt_obstacle_bins = Counter(
            previous_metadata.get("attempted_obstacle_parameter_bins", {})
        )
        self.success_terrain_profiles = Counter(
            previous_metadata.get("successful_terrain_profiles", {})
        )
        self.attempt_terrain_profiles = Counter(
            previous_metadata.get("attempted_terrain_profiles", {})
        )

        # 将 V1 Leap 数据集的旧字段迁移到通用字段，保证原目录可以续采。
        previous_success_gap_bins = previous_metadata.get(
            "successful_gap_bins",
            {},
        )
        previous_attempt_gap_bins = previous_metadata.get(
            "attempted_gap_bins",
            {},
        )
        if not self.success_obstacle_bins and previous_success_gap_bins:
            self.success_obstacle_bins.update(
                {
                    f"leap.length_m={bin_name}": count
                    for bin_name, count in previous_success_gap_bins.items()
                }
            )
        if not self.attempt_obstacle_bins and previous_attempt_gap_bins:
            self.attempt_obstacle_bins.update(
                {
                    f"leap.length_m={bin_name}": count
                    for bin_name, count in previous_attempt_gap_bins.items()
                }
            )
        if not self.success_terrain_profiles and previous_success_gap_bins:
            self.success_terrain_profiles["leap"] = sum(
                previous_success_gap_bins.values()
            )
        if not self.attempt_terrain_profiles and previous_attempt_gap_bins:
            self.attempt_terrain_profiles["leap"] = sum(
                previous_attempt_gap_bins.values()
            )

        # Compact geometry is sampled once when a simulator is constructed.
        # Formal datasets therefore append several short runs with different
        # seeds.  Preserve that provenance instead of exposing only the seed of
        # the final resumed process.
        self.collection_seeds = list(previous_metadata.get("collection_seeds", []))
        current_seed = int(self.env.cfg.seed)
        if current_seed not in self.collection_seeds:
            self.collection_seeds.append(current_seed)
        self.terrain_columns_per_seed = dict(
            previous_metadata.get("terrain_columns_per_seed", {})
        )
        self.terrain_columns_per_seed[str(current_seed)] = int(
            self.env.cfg.terrain.num_cols
        )

        # 课程学习已在 configure_collection 中关闭，因此环境对应的赛道画像
        # 在本次采集期间保持不变，可以只从 GPU 读取一次。
        self.obstacle_profiles = get_obstacle_profiles(self.env)
        self.metadata.update(
            {
                "dataset_version": 2,  # V2 支持任意 BarrierTrack 障碍组合。
                "teacher_checkpoint": self.teacher_checkpoint,  # 教师模型路径。
                # 教师模型内容指纹，可发现同名检查点被替换的情况。
                "teacher_checkpoint_sha256": self.teacher_checkpoint_sha256,
                "success_definition": self.success_definition,  # 成功判据快照。
                "terrain_options": self.terrain_options,  # 任务配置的候选障碍。
                # 每种障碍在 track_info_map 中两个参数槽位的语义。
                "obstacle_parameter_schema": {
                    obstacle_name: list(
                        OBSTACLE_PARAMETER_NAMES.get(
                            obstacle_name,
                            ("parameter_0", "parameter_1"),
                        )
                    )
                    for obstacle_name in self.terrain_options
                },
                "obstacle_bin_width": self.obstacle_bin_width,
                "action_source": "deterministic_teacher",  # 标签来自确定性教师。
                "partial_trajectories_retained": False,  # 只保留已结束的完整回合。
                "failed_complete_trajectories_retained": (
                    not self.success_traj_only
                ),
            }
        )
        # 分配 GPU rollout 缓冲区也可能触发原生层崩溃，因此先把断点续采所需
        # 的计数器写盘。
        self.dump_metadata()

    def check_stop(self):
        """达到成功轨迹目标或耗尽最大尝试次数时停止采集。"""

        enough_successes = self.total_traj_completed >= self.min_episodes
        attempts_exhausted = self.attempted_trajectories >= self.max_attempts
        return enough_successes or attempts_exhausted

    def update_traj_handler(self, env_i, step_slice):
        """在父类保存/丢弃轨迹前，统计结束结果及障碍参数分布。"""

        # step_slice 的最后一步包含 done；未结束的 rollout 分片不计为一次尝试。
        done = bool(self.rollout_storage.dones[step_slice.stop - 1, env_i])
        if done:
            # 优先使用环境显式提供的 successes，缺失时按失败处理，
            # 避免把普通超时误判为成功通过赛道。
            if self.transition_has_successes:
                success = bool(
                    self.transition_successes[step_slice.stop - 1, env_i]
                )
            else:
                success = False
            timeout = (
                bool(self.transition_timeouts[step_slice.stop - 1, env_i])
                if self.transition_has_timeouts
                else False
            )
            # 同时统计赛道的障碍组合，以及各障碍关键参数的数值分布。
            obstacle_profile = self.obstacle_profiles[env_i]
            profile_name = terrain_profile_name(obstacle_profile)
            obstacle_bin_keys = list(
                obstacle_parameter_bin_keys(
                    obstacle_profile,
                    self.obstacle_bin_width,
                )
            )
            self.attempted_trajectories += 1
            self.attempt_terrain_profiles[profile_name] += 1
            self.attempt_obstacle_bins.update(obstacle_bin_keys)
            if success:
                self.successful_trajectories += 1
                self.success_terrain_profiles[profile_name] += 1
                self.success_obstacle_bins.update(obstacle_bin_keys)
                self.termination_reasons["reached_success_position"] += 1
            else:
                self.failed_trajectories += 1
                reason = (
                    "timeout_or_border_before_success"
                    if timeout
                    else "fall_or_safety_termination"
                )
                self.termination_reasons[reason] += 1

        # 父类负责：成功轨迹切换到新目录；失败轨迹删除已写入的分片。
        return super().update_traj_handler(env_i, step_slice)

    def dump_metadata(self):
        """更新扩展采集统计，并复用父类逻辑写入 metadata.json。"""

        # 尚无完成回合时用 1 作分母，避免初始化阶段除以零。
        attempted = max(self.attempted_trajectories, 1)
        # 继续输出 Leap V1 使用的 gap 字段，避免旧分析脚本失效。
        leap_length_prefix = "leap.length_m="
        attempted_gap_bins = {
            key[len(leap_length_prefix):]: count
            for key, count in self.attempt_obstacle_bins.items()
            if key.startswith(leap_length_prefix)
        }
        successful_gap_bins = {
            key[len(leap_length_prefix):]: count
            for key, count in self.success_obstacle_bins.items()
            if key.startswith(leap_length_prefix)
        }
        self.metadata.update(
            {
                "attempted_trajectories": self.attempted_trajectories,
                "successful_trajectories": self.successful_trajectories,
                "retained_complete_trajectories": self.total_traj_completed,
                "failed_trajectories": self.failed_trajectories,
                "success_rate": self.successful_trajectories / attempted,
                "max_attempts": self.max_attempts,
                "collection_seeds": self.collection_seeds,
                "terrain_columns_per_seed": self.terrain_columns_per_seed,
                "termination_reasons": dict(self.termination_reasons),
                "attempted_terrain_profiles": dict(
                    sorted(self.attempt_terrain_profiles.items())
                ),
                "successful_terrain_profiles": dict(
                    sorted(self.success_terrain_profiles.items())
                ),
                "attempted_obstacle_parameter_bins": dict(
                    sorted(self.attempt_obstacle_bins.items())
                ),
                "successful_obstacle_parameter_bins": dict(
                    sorted(self.success_obstacle_bins.items())
                ),
                "attempted_gap_bins": dict(sorted(attempted_gap_bins.items())),
                "successful_gap_bins": dict(sorted(successful_gap_bins.items())),
            }
        )
        super().dump_metadata()

    def print_log(self):
        """输出成功数、尝试数、成功率和已保留帧数。"""

        attempted = max(self.attempted_trajectories, 1)
        print(
            "[COLLECT] "
            f"retained={self.total_traj_completed}/{self.min_episodes} "
            f"success={self.successful_trajectories} "
            f"attempts={self.attempted_trajectories}/{self.max_attempts} "
            f"rate={100.0 * self.successful_trajectories / attempted:.2f}% "
            f"frames={self.total_timesteps}"
        )

    def close(self):
        """删除所有正在写入的残缺轨迹，保存最终元数据；可安全重复调用。"""

        # 初始化尚未完成或此前已经关闭时直接返回。
        if self.closed or not hasattr(self, "traj_idxs"):
            return

        # 当前绑定到各环境的轨迹目录都属于尚未 done 的不完整回合，必须删除，
        # 否则 RolloutDataset 会把它们误当成有效示范。
        for env_i, traj_idx in enumerate(self.traj_idxs):
            traj_dir = osp.join(self.save_dir, f"trajectory_{traj_idx}")
            partial_length = int(self.dumped_traj_lengths[env_i])
            if osp.isdir(traj_dir):
                for filename in os.listdir(traj_dir):
                    os.remove(osp.join(traj_dir, filename))
                os.rmdir(traj_dir)
            # 父类在写分片时已经增加总帧数；删除分片后需同步扣回。
            self.total_timesteps = max(0, self.total_timesteps - partial_length)
            self.dumped_traj_lengths[env_i] = 0

        self.dump_metadata()
        self.closed = True
        print(f"[COLLECT] Dataset saved in {self.save_dir}")

    def __del__(self):
        """解释器正常析构时尽力清理；退出阶段的异常不再向外传播。"""

        try:
            self.close()
        except Exception:
            pass


def configure_collection(env_cfg, args):
    """把训练配置覆盖成适用于确定性成功轨迹采集的环境配置。"""

    # 用户没有显式指定时默认启用 64 个并行环境，并同步回写 args，
    # 使 task_registry 创建环境时看到同一个数值。
    if args.num_envs is None:
        env_cfg.env.num_envs = 64
        args.num_envs = 64
    is_compact = (
        getattr(env_cfg.terrain, "selected", None) == "CompactMultiGapTrack"
    )
    # A compact course is a real triangle mesh.  Combining one course per
    # camera environment exhausts an 8-GB GPU before PhysX reports a Python
    # exception (it exits with SIGSEGV instead).  Isaac Gym environments are
    # collision-isolated, so several camera environments can safely reuse a
    # physical course.  Keep enough independently sampled columns for geometry
    # diversity while bounding native mesh memory.
    requested_terrain_cols = (
        args.terrain_cols
        if args.terrain_cols is not None
        else (8 if is_compact else int(args.num_envs))
    )
    if requested_terrain_cols < 1:
        raise ValueError("--terrain_cols must be positive")
    if requested_terrain_cols > int(args.num_envs):
        raise ValueError("--terrain_cols cannot exceed --num_envs")
    env_cfg.terrain.num_cols = min(
        int(env_cfg.terrain.num_cols), int(requested_terrain_cols)
    )
    # 仅在命令行提供 seed 时覆盖配置文件中的随机种子。
    if args.seed is not None:
        env_cfg.seed = args.seed
    env_cfg.env.episode_length_s = args.episode_length  # 单回合最长时间 [s]。
    # 极大的重采样周期使一个回合内的速度指令保持不变。
    env_cfg.commands.resampling_time = 1.0e9
    # Compact courses terminate from their sampled final edge plus stable
    # landing contact. Legacy tasks retain the fixed-x finish condition.
    env_cfg.termination.timeout_at_finished = not is_compact
    # 未显式传参时保留各任务自己的成功位置，例如 Jump=3.4、Leap V1=3.8。
    if args.success_pos_x is not None:
        env_cfg.termination.success_pos_x = args.success_pos_x
        if is_compact:
            env_cfg.auxiliary_supervision.dynamic_compact_success = False
            env_cfg.termination.timeout_at_finished = True
    env_cfg.termination.timeout_at_border = True  # 触碰赛道边界立即结束。
    env_cfg.terrain.curriculum = False  # 关闭按表现升降难度的课程学习。
    env_cfg.domain_rand.push_robots = False  # 关闭外力推扰，采集干净首轮 BC 数据。

    if args.disable_proprio_latency and hasattr(
        env_cfg.sensor, "proprioception"
    ):
        env_cfg.sensor.proprioception.latency_range = [0.0, 0.0]
    if args.disable_camera_latency and hasattr(env_cfg.sensor, "forward_camera"):
        env_cfg.sensor.forward_camera.latency_range = [0.0, 0.0]
        env_cfg.sensor.forward_camera.refresh_duration = (
            env_cfg.sim.dt * env_cfg.control.decimation
        )
    if args.disable_perlin and hasattr(env_cfg.terrain, "BarrierTrack_kwargs"):
        env_cfg.terrain.BarrierTrack_kwargs["add_perlin_noise"] = False
        env_cfg.terrain.BarrierTrack_kwargs["border_perlin_noise"] = False

    # 可选地对齐 scripts/play.py 中的 Jump 可视化条件，用于首轮
    # 教师成功轨迹采集。只改变采集时的地形、速度和初始位置；
    # 终点成功信号仍然保持开启，不照搬 play.py 的无限回放设置。
    if args.match_play:
        env_cfg.terrain.max_init_terrain_level = 0
        env_cfg.commands.ranges.lin_vel_x = [1.2, 1.2]
        env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
        env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
        # go2_jump 的 LeggedRobotField 环境不实施该目标位置预裁剪，
        # 而 distill 使用的 RobotFieldNoisy 会实际执行它。采集教师轨迹时
        # 关闭此差异，保证与教师训练/回放的控制动力学一致。
        env_cfg.control.computer_clip_torque = False
        env_cfg.domain_rand.init_base_pos_range = {
            "x": [0.6, 0.6],
            "y": [-0.05, 0.05],
        }


@torch.no_grad()
def collect(args):
    """创建环境与教师策略，采集数据，并检查最终数据集质量。"""

    if args.obstacle_bin_width <= 0:
        raise ValueError("--obstacle_bin_width must be positive")

    # 读取任务配置；教师检查点、默认输出目录和成功位置均以该任务为准。
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    checkpoint = resolve_teacher_checkpoint(args.checkpoint_path, train_cfg)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Teacher checkpoint does not exist: {checkpoint}")

    # 应用本脚本专用覆盖项，然后创建并行仿真环境。
    configure_collection(env_cfg, args)
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    # 把通用命令行参数（如设备、恢复设置等）同步到训练配置。
    _, train_cfg = update_cfg_from_args(None, train_cfg, args)

    # 保存器要求普通字典；先放训练配置，再合并环境配置。
    config = class_to_dict(train_cfg)
    config.update(class_to_dict(env_cfg))
    if "teacher_policy" not in config["algorithm"]:
        raise ValueError(
            f"Task {args.task!r} does not define algorithm.teacher_policy"
        )
    # 教师网络读取特权高度观测，其结构必须与检查点完全一致。
    teacher_cfg = config["algorithm"]["teacher_policy"]
    teacher = build_actor_critic(
        env,
        config["algorithm"]["teacher_policy_class_name"],
        teacher_cfg,
    ).to(env.device)
    # strict=True 可在采集前发现网络结构或参数名不匹配，防止静默漏载权重。
    checkpoint_data = torch.load(checkpoint, map_location=env.device)
    teacher.load_state_dict(checkpoint_data["model_state_dict"], strict=True)
    # 关闭训练模式，使 Dropout、BatchNorm 等模块按确定性推理方式工作。
    teacher.eval()

    # 未指定输出目录时，沿用所选任务的 pretrain_dataset.data_dir。
    if args.output_dir is None:
        output_dir = Path(config["runner"]["pretrain_dataset"]["data_dir"])
    else:
        output_dir = Path(args.output_dir).expanduser().resolve()

    terrain_kwargs = config["terrain"].get("BarrierTrack_kwargs")
    if not terrain_kwargs:
        raise ValueError(
            f"Task {args.task!r} does not define terrain.BarrierTrack_kwargs"
        )
    terrain_options = list(terrain_kwargs.get("options", []))

    # 与 LeggedRobotField 的默认逻辑保持一致：配置未指定 success_pos_x 时，
    # 使用整个 BarrierTrack 的长度作为成功位置。
    success_pos_x = getattr(env_cfg.termination, "success_pos_x", None)
    if success_pos_x is None:
        success_pos_x = (
            env.terrain.env_block_length * env.terrain.n_blocks_per_track
        )

    # 把通用成功判据和赛道布局快照写进 metadata，避免绑定某一种障碍几何。
    dynamic_compact_success = bool(
        getattr(
            getattr(env_cfg, "auxiliary_supervision", None),
            "dynamic_compact_success",
            False,
        )
    )
    success_definition = {
        "type": (
            "sampled_final_gap_stable_landing"
            if dynamic_compact_success
            else "explicit_finish_position"
        ),
        "failure_must_not_be_active": True,
        "task": args.task,
        "terrain_options": terrain_options,
        "track_block_length_m": float(env.terrain.env_block_length),
        "blocks_per_track": int(env.terrain.n_blocks_per_track),
    }
    if dynamic_compact_success:
        success_definition.update(
            final_landing_margin_m=float(
                env_cfg.auxiliary_supervision.final_landing_margin
            ),
            final_contact_steps=int(
                env_cfg.auxiliary_supervision.final_contact_steps
            ),
        )
    else:
        success_definition["success_pos_x_m"] = float(success_pos_x)
    # 计算教师权重指纹，避免仅凭文件名无法区分模型内容。
    checkpoint_hash = file_sha256(checkpoint)
    print(f"[COLLECT] teacher      : {checkpoint}")
    print(f"[COLLECT] sha256      : {checkpoint_hash}")
    print(f"[COLLECT] output       : {output_dir}")
    print(f"[COLLECT] task         : {args.task}")
    print(f"[COLLECT] terrain      : {terrain_options or ['plane']}")
    print(f"[COLLECT] terrain cols : {env_cfg.terrain.num_cols}")
    if dynamic_compact_success:
        print(
            "[COLLECT] success      : sampled final Gap far edge + {:.3f} m, "
            "{} contact steps".format(
                float(env_cfg.auxiliary_supervision.final_landing_margin),
                int(env_cfg.auxiliary_supervision.final_contact_steps),
            )
        )
    else:
        print(f"[COLLECT] success x    : {float(success_pos_x):.3f} m")
    print(f"[COLLECT] environments : {env.num_envs}")
    print(f"[COLLECT] target       : {args.target_trajectories}")

    # 配置只保留成功完整回合的专用保存器。
    runner = CleanSuccessDemonstrationSaver(
        env=env,  # 并行 Isaac Gym 环境。
        policy=teacher,  # 负责生成动作与标签的教师策略。
        save_dir=str(output_dir),  # 数据集直接保存到此目录。
        rollout_storage_length=args.rollout_length,  # GPU 内存中的分片长度。
        min_timesteps=0,  # 停止逻辑由成功回合数与最大尝试数控制。
        min_episodes=args.target_trajectories,  # 目标成功轨迹数。
        max_attempts=args.max_attempts,  # 最大总尝试回合数。
        use_critic_obs=True,  # 教师使用含高度图的特权观测产生动作。
        success_traj_only=not args.include_failures,
        # 深度观测按归一化图像格式拆分压缩，降低磁盘占用。
        obs_disassemble_mapping={"forward_depth": "normalized_image"},
        demo_by_sample=False,  # 使用动作分布均值，保证教师标签为确定性动作。
        teacher_checkpoint=str(checkpoint),
        teacher_checkpoint_sha256=checkpoint_hash,
        success_definition=success_definition,
        terrain_options=terrain_options,
        obstacle_bin_width=args.obstacle_bin_width,
    )

    # 无论正常完成、Ctrl+C 还是 SystemExit，都调用 close 清除残缺轨迹。
    try:
        runner.collect_and_save(config=config)
    except (KeyboardInterrupt, SystemExit):
        print("\n[COLLECT] Interrupted; discarding incomplete trajectories.")
    finally:
        runner.close()

    # close 后根据实际完成结果做硬性质量门控。
    attempted = max(runner.attempted_trajectories, 1)
    success_rate = runner.successful_trajectories / attempted
    # 达到最大尝试次数但成功轨迹不足时，将本次采集判为失败。
    if runner.total_traj_completed < args.target_trajectories:
        raise RuntimeError(
            f"Collection stopped with only {runner.total_traj_completed} successful "
            f"trajectories after {runner.attempted_trajectories} attempts."
        )
    # 即便数量达标，整体成功率过低也拒绝该数据集。
    if not args.include_failures and success_rate < args.min_success_rate:
        raise RuntimeError(
            f"Collection success rate {success_rate:.3f} is below the required "
            f"{args.min_success_rate:.3f}."
        )

    print(
        f"[COLLECT] COMPLETE: {runner.total_traj_completed} retained complete "
        f"trajectories ({runner.successful_trajectories} successful), "
        f"{success_rate * 100.0:.2f}% success rate."
    )


if __name__ == "__main__":
    # 在项目通用参数基础上注册本采集脚本的专用命令行参数。
    args = get_args(
        custom_args=[
            {
                # 教师模型文件；为空时读取所选任务的 teacher_ac_path。
                "name": "--checkpoint_path",
                "type": str,
                "default": None,
                "help": (
                    "Teacher checkpoint; defaults to the selected task's "
                    "algorithm.teacher_ac_path."
                ),
            },
            {
                # 最终需要保留的完整成功回合数。
                "name": "--target_trajectories",
                "type": int,
                "default": 2000,
                "help": "Number of complete successful trajectories to retain.",
            },
            {
                # 成功数尚未达标时允许执行的最大总回合数。
                "name": "--max_attempts",
                "type": int,
                "default": 4000,
                "help": "Abort if this many episodes do not produce the target.",
            },
            {
                "name": "--include_failures",
                "action": "store_true",
                "default": False,
                "help": (
                    "Retain complete failed episodes as temporal-belief "
                    "supervision; target_trajectories then counts all complete episodes."
                ),
            },
            {
                # 采集结束后的最低整体成功率质量门槛。
                "name": "--min_success_rate",
                "type": float,
                "default": 0.80,
                "help": "Required collection success rate.",
            },
            {
                # 可覆盖任务配置中的成功位置；为空时保留各任务自己的阈值。
                "name": "--success_pos_x",
                "type": float,
                "default": None,
                "help": (
                    "Successful finish position relative to track origin; "
                    "defaults to the selected task configuration."
                ),
            },
            {
                # 单回合允许的最长仿真时间，单位为秒。
                "name": "--episode_length",
                "type": float,
                "default": 8.0,
                "help": "Maximum episode duration in seconds.",
            },
            {
                "name": "--terrain_cols",
                "type": int,
                "default": None,
                "help": (
                    "Number of independently sampled physical terrain columns; "
                    "compact camera collection defaults to 8 to bound native "
                    "triangle-mesh memory."
                ),
            },
            {
                # 每次驻留 GPU 内存、随后批量写盘的 rollout 步数。
                "name": "--rollout_length",
                "type": int,
                "default": 64,
                "help": "In-memory rollout chunk length.",
            },
            {
                # 连续障碍参数（长度、高度、角度等）的统计分桶宽度。
                "name": "--obstacle_bin_width",
                "type": float,
                "default": 0.1,
                "help": "Bin width for obstacle-parameter statistics.",
            },
            {
                # 将 Jump 采集条件与 scripts/play.py 中的可视化回放对齐。
                "name": "--match_play",
                "action": "store_true",
                "default": False,
                "help": (
                    "Use terrain level 0, 1.2 m/s command, and the same "
                    "initial x/y range as scripts/play.py."
                ),
            },
            {
                # 可选的输出目录；为空时读取蒸馏配置中的默认目录。
                "name": "--output_dir",
                "type": str,
                "default": None,
                "help": (
                    "Dataset directory; defaults to the selected task's "
                    "runner.pretrain_dataset.data_dir."
                ),
            },
            {
                "name": "--disable_proprio_latency",
                "action": "store_true",
                "default": False,
                "help": "Collect a stage-one dataset without proprioceptive latency.",
            },
            {
                "name": "--disable_camera_latency",
                "action": "store_true",
                "default": False,
                "help": (
                    "Collect current depth at every policy step for stage-one "
                    "visual-latent alignment."
                ),
            },
            {
                "name": "--disable_perlin",
                "action": "store_true",
                "default": False,
                "help": "Disable BarrierTrack Perlin perturbations while collecting.",
            },
        ]
    )
    # get_args 的通用默认任务并非蒸馏任务；未指定 --task 时仍以 Leap V1
    # 作为向后兼容的默认值。采集 Jump 时传入 --task go2_jump_distill。
    if args.task == "anymal_c_flat":
        args.task = "go2_leap_distill_v1"
    collect(args)
