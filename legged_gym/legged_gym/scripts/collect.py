""" DAgger 轨迹数据收集脚本

用于收集教师策略在仿真环境中的 rollout 轨迹数据，供蒸馏训练（train.py）使用。

两种运行模式：
  1. DemonstrationSaver（首次收集，不加 --load_run）：
     纯教师策略 rollout，生成初始训练数据
     数据保存到 config 中 pretrain_dataset.data_dir 指定的目录

  2. DaggerSaver（后续 DAgger 迭代，加 --load_run）：
     学生+教师混合策略 rollout（以一定概率使用教师动作）
     数据标签始终由教师策略生成（无论实际执行的是学生还是教师动作）
     每次检测到新的学生模型 checkpoint 会自动加载

数据存储结构：
  <data_dir>/
    └── <timestamp>_<track_info>_.../     ← 自动生成的时间戳子目录
          ├── metadata.json               ← 元数据（obs_segments, config 等）
          ├── trajectory_0/
          │     ├── traj_000000_000064.pickle
          │     └── ...
          ├── trajectory_1/
          │     └── ...
          └── ...

用法：
  # 首次收集（纯教师策略）
  python legged_gym/scripts/collect.py --headless --task go2_distill

  # DAgger 迭代收集（学生+教师混合）
  python legged_gym/scripts/collect.py --headless --task go2_distill --load_run <训练run目录>

  # 可选参数
  --teacher_prob 0.5   # 覆盖使用教师动作的概率
  --action_std 0.1     # 覆盖 rollout 时的动作噪声标准差
  --log                # 记录到 tensorboard
"""
import isaacgym
from collections import OrderedDict
import torch
from datetime import datetime
import numpy as np
np.float = float
import os
import json
import os.path as osp
from pathlib import Path

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import get_args
from legged_gym.utils.task_registry import task_registry
from legged_gym.utils.helpers import update_cfg_from_args, class_to_dict, update_class_from_dict
from legged_gym.debugger import break_into_debugger

from rsl_rl.modules import build_actor_critic
from rsl_rl.runners.dagger_saver import DemonstrationSaver, DaggerSaver


def resolve_training_run(load_run, experiment_name):
    """Resolve a DAgger student run without depending on the current cwd."""
    candidate = Path(load_run).expanduser()
    if candidate.is_absolute():
        candidates = [candidate]
    else:
        candidates = [
            Path(LEGGED_GYM_ROOT_DIR) / "logs" / experiment_name / candidate,
            Path(LEGGED_GYM_ROOT_DIR) / "logs" / candidate,
            candidate,
        ]
    for path in candidates:
        path = path.resolve()
        if (path / "config.json").is_file():
            return path
    raise FileNotFoundError(
        "Cannot find config.json for student run {!r}; checked {}".format(
            load_run,
            [str(path) for path in candidates],
        )
    )


def override_leap_gap_width(env_cfg, gap_width_min=None, gap_width_max=None):
    """Override the generated leap-gap width range before creating terrain."""
    if gap_width_min is None and gap_width_max is None:
        return None

    track_kwargs = env_cfg.terrain.BarrierTrack_kwargs
    if "leap" not in track_kwargs.get("options", []):
        raise ValueError(
            "--gap_width_min/--gap_width_max require a BarrierTrack task "
            "whose options include 'leap'"
        )
    leap_kwargs = track_kwargs.get("leap")
    if not isinstance(leap_kwargs, dict):
        raise ValueError("BarrierTrack_kwargs.leap must be a dictionary")
    configured_range = leap_kwargs.get("length")
    if (
        not isinstance(configured_range, (tuple, list))
        or len(configured_range) != 2
    ):
        raise ValueError(
            "BarrierTrack_kwargs.leap.length must be a two-value range"
        )

    lower = (
        float(configured_range[0])
        if gap_width_min is None
        else float(gap_width_min)
    )
    upper = (
        float(configured_range[1])
        if gap_width_max is None
        else float(gap_width_max)
    )
    if lower <= 0.0 or upper <= 0.0:
        raise ValueError("Leap gap widths must be positive")
    if lower > upper:
        raise ValueError(
            "--gap_width_min cannot be greater than --gap_width_max"
        )

    # Use a list to match the serialized distillation config and ensure the
    # effective range is included in the dataset metadata/config snapshot.
    leap_kwargs["length"] = [lower, upper]
    print(
        "[CONFIG] leap gap width range: "
        "{:.3f} to {:.3f} m".format(lower, upper)
    )
    return lower, upper


def apply_nominal_collection_domain(env_cfg):
    """Match the deployable nominal acceptance distribution during DAgger."""
    domain_rand = env_cfg.domain_rand
    for name in (
        "randomize_friction",
        "randomize_base_mass",
        "randomize_com",
        "randomize_motor",
    ):
        if hasattr(domain_rand, name):
            setattr(domain_rand, name, False)

    # CompactMultiGapTrack already encodes the trained Gap-1 approach in the
    # task's base init position.  A zero relative reset offset therefore
    # matches 1_play.py --nominal; the legacy BarrierTrack offset is 0.4 m.
    reset_x = (
        0.0
        if getattr(env_cfg.terrain, "selected", None) == "CompactMultiGapTrack"
        else 0.4
    )
    domain_rand.init_base_pos_range = {
        "x": [reset_x, reset_x],
        "y": [0.0, 0.0],
    }
    domain_rand.init_base_rot_range = {
        "roll": [0.0, 0.0],
        "pitch": [0.0, 0.0],
        "yaw": [0.0, 0.0],
    }
    if isinstance(getattr(domain_rand, "init_base_vel_range", None), dict):
        domain_rand.init_base_vel_range = {
            key: [0.0, 0.0]
            for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
    else:
        domain_rand.init_base_vel_range = [0.0, 0.0]
    domain_rand.init_dof_pos_ratio_range = [1.0, 1.0]
    domain_rand.init_dof_vel_range = [0.0, 0.0]

    if hasattr(env_cfg.sensor, "proprioception"):
        env_cfg.sensor.proprioception.latency_range = [0.0, 0.0]
    if hasattr(env_cfg.terrain, "BarrierTrack_kwargs"):
        env_cfg.terrain.BarrierTrack_kwargs["add_perlin_noise"] = False
        env_cfg.terrain.BarrierTrack_kwargs["border_perlin_noise"] = False

    print(
        "[CONFIG] nominal DAgger domain: fixed dynamics/reset, "
        "zero proprio latency, flat track"
    )


def apply_play_matched_jump_distribution(env_cfg):
    """Match the fixed Jump teacher-data and smoke-evaluation distribution."""

    track_kwargs = env_cfg.terrain.BarrierTrack_kwargs
    if "jump" not in track_kwargs.get("options", []):
        raise ValueError(
            "--match_play requires a BarrierTrack task whose options include 'jump'"
        )

    env_cfg.terrain.curriculum = False
    env_cfg.terrain.max_init_terrain_level = 0
    env_cfg.commands.resampling_time = 1.0e9
    env_cfg.commands.ranges.lin_vel_x = [1.2, 1.2]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.init_base_pos_range = {
        "x": [0.6, 0.6],
        "y": [-0.05, 0.05],
    }
    # LeggedRobotField did not apply this pre-PD target-position clipping when
    # the Jump teacher was trained. Keep DAgger dynamics aligned with the
    # teacher dataset and 1_play.py; final motor torque saturation stays on.
    env_cfg.control.computer_clip_torque = False
    env_cfg.termination.timeout_at_finished = True
    env_cfg.termination.timeout_at_border = True
    print(
        "[CONFIG] play-matched Jump distribution: velocity=1.2 m/s, "
        "terrain_level=0, initial_x=0.6 m"
    )


def main(args):
    # ==================== 选择运行器类型 ====================
    # 有 --load_run → DaggerSaver（DAgger 迭代模式）
    # 无 --load_run → DemonstrationSaver（首次纯教师收集）
    RunnerCls = DaggerSaver if args.load_run else DemonstrationSaver
    success_traj_only = args.success_traj_only

    # ==================== 加载配置 ====================
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    training_policy_logdir = None
    if RunnerCls == DaggerSaver:
        # DAgger 模式：从之前的训练 run 目录加载 config，确保环境配置与训练时一致
        training_policy_logdir = resolve_training_run(
            args.load_run,
            train_cfg.runner.experiment_name,
        )
        with (training_policy_logdir / "config.json").open("r") as f:
            d = json.load(f, object_pairs_hook= OrderedDict)
            update_class_from_dict(env_cfg, d, strict= True)
            update_class_from_dict(train_cfg, d, strict= True)

    # ``update_cfg_from_args`` historically applies ``--seed`` only to the
    # training config, while ``task_registry.make_env`` seeds Isaac Gym from
    # ``env_cfg.seed``. A loaded DAgger run would therefore silently force
    # every collection back to its saved seed (normally 1). Apply an explicit
    # CLI seed to both configs before creating the simulator and terrain.
    if args.seed is not None:
        env_cfg.seed = args.seed
        train_cfg.seed = args.seed

    requested_teacher_checkpoint = None
    if args.teacher_checkpoint_path is not None:
        requested_teacher_checkpoint = osp.abspath(osp.expanduser(
            args.teacher_checkpoint_path
        ))
        if not osp.isfile(requested_teacher_checkpoint):
            raise FileNotFoundError(
                "Teacher checkpoint not found: {}".format(
                    requested_teacher_checkpoint
                )
            )
        train_cfg.algorithm.teacher_ac_path = requested_teacher_checkpoint

    if args.enable_torque_safety_projection:
        if not 0.0 < args.torque_safety_scale <= 1.0:
            raise ValueError("--torque_safety_scale must be in (0, 1]")
        env_cfg.control.computer_clip_torque = True
        env_cfg.control.computer_clip_torque_use_actual_state = True
        env_cfg.control.computer_clip_torque_limit_scale = (
            args.torque_safety_scale
        )

    if args.hardware_velocity_margin is not None:
        margin = float(args.hardware_velocity_margin)
        if not 0.0 < margin <= 1.0:
            raise ValueError("--hardware_velocity_margin must be in (0, 1]")
        hardware_limits = (30.1, 30.1, 15.7) * 4
        env_cfg.asset.dof_velocity_override = [
            margin * limit for limit in hardware_limits
        ]

    if args.match_play:
        apply_play_matched_jump_distribution(env_cfg)

    if args.nominal:
        if args.match_play:
            raise ValueError("--nominal and --match_play are mutually exclusive")
        if args.perlin_only:
            raise ValueError("--nominal and --perlin_only are mutually exclusive")
        apply_nominal_collection_domain(env_cfg)

    # Keep DAgger curricula aligned with train.py and 1_play.py. Each flag
    # removes exactly one named dynamics axis; every unspecified reset,
    # sensor and dynamics randomization remains active in saved metadata.
    for axis, attribute in (
        ("friction", "randomize_friction"),
        ("mass", "randomize_base_mass"),
        ("com", "randomize_com"),
        ("motor", "randomize_motor"),
    ):
        if getattr(args, "disable_{}_randomization".format(axis), False):
            if hasattr(env_cfg.domain_rand, attribute):
                setattr(env_cfg.domain_rand, attribute, False)

    if args.disable_proprio_latency and hasattr(
        env_cfg.sensor, "proprioception"
    ):
        env_cfg.sensor.proprioception.latency_range = [0.0, 0.0]
    if args.disable_camera_latency and hasattr(env_cfg.sensor, "forward_camera"):
        env_cfg.sensor.forward_camera.latency_range = [0.0, 0.0]
        env_cfg.sensor.forward_camera.refresh_duration = (
            env_cfg.sim.dt * env_cfg.control.decimation
        )

    effective_gap_width_range = override_leap_gap_width(
        env_cfg,
        gap_width_min=args.gap_width_min,
        gap_width_max=args.gap_width_max,
    )

    ####### 自定义选项：扩大数据分布（按需取消注释）#######
    # env_cfg.env.num_envs = 6           # 减少并行环境数
    # env_cfg.terrain.curriculum = True   # 开启课程学习
    # env_cfg.terrain.max_init_terrain_level = 0  # 初始地形难度
    # env_cfg.terrain.border_size = 1.    # 地形边界大小
    ############# 预设地形布局 #############
    # 使用 distill config 中已有的地形设置，不再强制覆盖
    # 原值: env_cfg.terrain.num_rows = 8; env_cfg.terrain.num_cols = 40  # 太大导致 OOM 段错误
    if args.disable_perlin and args.perlin_only:
        raise ValueError("--disable_perlin and --perlin_only are mutually exclusive")
    if args.disable_perlin:
        env_cfg.terrain.BarrierTrack_kwargs["add_perlin_noise"] = False
        env_cfg.terrain.BarrierTrack_kwargs["border_perlin_noise"] = False
    if args.perlin_only:
        if not env_cfg.terrain.BarrierTrack_kwargs.get("add_perlin_noise", False):
            raise ValueError("--perlin_only requires BarrierTrack Perlin noise to be enabled")
        z_scale = env_cfg.terrain.TerrainPerlin_kwargs.get("zScale")
        if not isinstance(z_scale, (tuple, list)) or len(z_scale) != 2:
            raise ValueError(
                "--perlin_only requires TerrainPerlin_kwargs.zScale=[min, max]"
            )
        no_perlin_threshold = float(
            env_cfg.terrain.BarrierTrack_kwargs["no_perlin_threshold"]
        )
        env_cfg.terrain.TerrainPerlin_kwargs["zScale"] = [
            max(float(z_scale[0]), no_perlin_threshold),
            float(z_scale[1]),
        ]
    # Done custom settings

    # ==================== 创建环境 ====================
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    _, train_cfg = update_cfg_from_args(None, train_cfg, args)

    # Re-apply the explicit teacher after every config transformation.  This
    # is also an invariant check: a DAgger run must never silently label data
    # with the checkpoint restored from the student's config.json.
    if requested_teacher_checkpoint is not None:
        train_cfg.algorithm.teacher_ac_path = requested_teacher_checkpoint

    # 合并 env_cfg 和 train_cfg 为统一 config 字典
    config = class_to_dict(train_cfg)
    config.update(class_to_dict(env_cfg))
    # A historical DAgger config is loaded into both config objects above, so
    # env_cfg also contains a stale copy of the training ``algorithm`` block.
    # The merge therefore restores its old teacher unless the explicit CLI
    # value is applied to the final serialized/runtime dictionary as well.
    if requested_teacher_checkpoint is not None:
        config["algorithm"][
            "teacher_ac_path"
        ] = requested_teacher_checkpoint
    if requested_teacher_checkpoint is not None:
        actual_teacher_checkpoint = osp.abspath(osp.expanduser(
            config["algorithm"]["teacher_ac_path"]
        ))
        if actual_teacher_checkpoint != requested_teacher_checkpoint:
            raise RuntimeError(
                "Teacher checkpoint override was lost: requested={!r}, "
                "actual={!r}".format(
                    requested_teacher_checkpoint,
                    actual_teacher_checkpoint,
                )
            )
        print("[CONFIG] DAgger teacher checkpoint:", actual_teacher_checkpoint)

    # 教师动作概率：None 时使用 config 中的默认值
    teacher_act_prob = config["algorithm"]["teacher_act_prob"] if args.teacher_prob is None else args.teacher_prob
    # 动作噪声标准差：None 时使用 config 中的默认值
    action_std = config["policy"]["init_noise_std"] if args.action_std is None else args.action_std
    # Persist collection-time overrides explicitly.  Several DAgger controls
    # affect the executed state distribution without belonging to env_cfg or
    # train_cfg, so the ordinary config snapshot alone cannot reconstruct the
    # dataset provenance.
    config["collection"] = {
        "runner": RunnerCls.__name__,
        "seed": args.seed,
        "teacher_act_prob": teacher_act_prob,
        "teacher_action_blend": args.teacher_blend,
        "action_sample_std": action_std,
        "training_checkpoint_path": args.training_checkpoint_path,
        "teacher_checkpoint_path": config["algorithm"]["teacher_ac_path"],
        "requested_teacher_checkpoint_path": requested_teacher_checkpoint,
        "student_belief_alpha": args.student_belief_alpha,
        "torque_safety_projection": bool(args.enable_torque_safety_projection),
        "torque_safety_scale": (
            args.torque_safety_scale
            if args.enable_torque_safety_projection
            else None
        ),
        "hardware_velocity_margin": args.hardware_velocity_margin,
        "target_timesteps": args.target_timesteps,
        "target_trajectories": args.target_trajectories,
        "nominal": bool(args.nominal),
        "disable_perlin": bool(args.disable_perlin),
        "disabled_dynamics_axes": [
            axis
            for axis in ("friction", "mass", "com", "motor")
            if getattr(args, "disable_{}_randomization".format(axis), False)
        ],
    }

    # ==================== 创建并加载教师策略 ====================
    # 使用 distill config 中指定的 teacher_policy_class_name 构建网络
    policy = build_actor_critic(
        env,
        config["algorithm"]["teacher_policy_class_name"],  # e.g. "EncoderStateAcRecurrent" (Go2)
        config["algorithm"]["teacher_policy"],              # 网络结构参数
    ).to(env.device)

    # 加载教师模型权重
    if config["algorithm"]["teacher_ac_path"] is not None:
        # 支持 {LEGGED_GYM_ROOT_DIR} 路径变量
        if "{LEGGED_GYM_ROOT_DIR}" in config["algorithm"]["teacher_ac_path"]:
            config["algorithm"]["teacher_ac_path"] = config["algorithm"]["teacher_ac_path"].format(
                LEGGED_GYM_ROOT_DIR= LEGGED_GYM_ROOT_DIR
            )
        state_dict = torch.load(config["algorithm"]["teacher_ac_path"], map_location= "cpu")
        teacher_actor_critic_state_dict = state_dict["model_state_dict"]
        policy.load_state_dict(teacher_actor_critic_state_dict)

    # ==================== 配置数据保存目录 ====================
    # 提取赛道障碍类型，用于目录命名（如 "jumpleaphurdle..."）
    track_header = "".join(env_cfg.terrain.BarrierTrack_kwargs["options"])
    datadir = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "logs")
    configured_data_root = config["runner"]["pretrain_dataset"]["data_dir"]
    if args.output_dir is not None:
        data_root = osp.abspath(osp.expanduser(args.output_dir))
    elif isinstance(configured_data_root, (tuple, list)):
        raise ValueError(
            "collect.py needs --output_dir when pretrain_dataset.data_dir is a list"
        )
    elif RunnerCls == DaggerSaver and args.task == "go2_leap_distill_v1":
        data_root = osp.join(datadir, "go2_leap_dagger_trajs_v1")
    else:
        data_root = configured_data_root

    if args.target_trajectories is not None:
        min_episodes = args.target_trajectories
        min_timesteps = (
            0 if args.target_timesteps is None else args.target_timesteps
        )
    elif args.target_timesteps is not None:
        min_episodes = 0
        min_timesteps = args.target_timesteps
    else:
        min_timesteps = 1e9
        min_episodes = 1e6 if RunnerCls == DaggerSaver else 2e5

    runner_kwargs = dict(
        env= env,
        policy= policy,

        # 保存路径：<data_dir>/<timestamp>_<关键超参数>/
        save_dir= osp.join(
            data_root,
            datetime.now().strftime('%b%d_%H-%M-%S') + "_" + "".join([
                # --- 目录名编码关键超参数，方便区分不同批次的收集数据 ---
                track_header,  # 障碍类型列表
                "_lowBorder" if env_cfg.terrain.BarrierTrack_kwargs["border_height"] < 0 else "",
                "_trackWidth{:.1f}".format(env_cfg.terrain.BarrierTrack_kwargs["track_width"]) if env_cfg.terrain.BarrierTrack_kwargs["track_width"] < 1.8 else "",
                "_blockLength{:.1f}".format(env_cfg.terrain.BarrierTrack_kwargs["track_block_length"]) if env_cfg.terrain.BarrierTrack_kwargs["track_block_length"] > 1.6 else "",
                "_addMassMin{:.1f}".format(env_cfg.domain_rand.added_mass_range[0]) if env_cfg.domain_rand.added_mass_range[0] > 1. else "",
                "_teacherProb{:.1f}".format(teacher_act_prob),  # 教师动作概率
                (
                    "_teacherBlend{:.2f}".format(args.teacher_blend)
                    if args.teacher_blend is not None
                    else ""
                ),
                "_randOrder" if env_cfg.terrain.BarrierTrack_kwargs.get("randomize_obstacle_order", False) else "",
                (
                    "_gapWidth{:.2f}-{:.2f}".format(
                        *effective_gap_width_range
                    )
                    if effective_gap_width_range is not None
                    else ""
                ),
                "_flat" if not env_cfg.terrain.BarrierTrack_kwargs.get("add_perlin_noise", False) else "",
                "_perlinOnly" if args.perlin_only else "",
                # 柏林噪声无噪比例
                ("_noPerlinRate{:.1f}".format(
                    (env_cfg.terrain.BarrierTrack_kwargs["no_perlin_threshold"] - env_cfg.terrain.TerrainPerlin_kwargs["zScale"][0]) / \
                    (env_cfg.terrain.TerrainPerlin_kwargs["zScale"][1] - env_cfg.terrain.TerrainPerlin_kwargs["zScale"][0])
                ) if env_cfg.terrain.BarrierTrack_kwargs.get("add_perlin_noise", False)
                    and isinstance(env_cfg.terrain.TerrainPerlin_kwargs["zScale"], (tuple, list)) else ""),
                ("_fric{:.1f}-{:.1f}".format(*env_cfg.domain_rand.friction_range)),  # 摩擦范围
                "_successOnly" if success_traj_only else "",
                "_aStd{:.2f}".format(action_std) if (action_std > 0. and RunnerCls == DaggerSaver) else "",
            ] + ([] if RunnerCls == DemonstrationSaver else [
                "_" + "_".join(training_policy_logdir.name.split("_")[:2])
            ])
            ),
        ),

        # --- 收集参数 ---
        rollout_storage_length= 256,  # 每次 rollout 的步数（缓冲区大小）
        min_timesteps= min_timesteps,
        min_episodes= min_episodes,
        use_critic_obs= True,          # 教师策略使用特权观测（critic_obs）生成动作
        success_traj_only= success_traj_only,  # 是否只保存成功的轨迹
        obs_disassemble_mapping= dict(
            forward_depth= "normalized_image",  # 深度图保存时使用图像压缩
        ),
        demo_by_sample= config["algorithm"].get("action_labels_from_sample", False),  # True: 采样动作; False: 确定性动作
    )

    # ==================== DAgger 模式额外参数 ====================
    if RunnerCls == DaggerSaver:
        runner_kwargs.update(dict(
            # 学生训练策略的日志目录（DaggerSaver 会定期加载最新的学生模型）
            training_policy_logdir= str(training_policy_logdir),
            training_checkpoint_path=args.training_checkpoint_path,
            training_policy_belief_alpha=args.student_belief_alpha,
            teacher_act_prob= teacher_act_prob,                # 使用教师动作的概率（而非学生动作）
            update_times_scale= config["algorithm"].get("update_times_scale", 1e5),  # 教师动作概率衰减 scale
            action_sample_std= action_std,                    # 学生动作采样时的噪声标准差
            teacher_action_blend= args.teacher_blend,         # 每步平滑教师引导比例
            log_to_tensorboard= args.log,                     # 是否记录到 tensorboard
        ))

    # ==================== 启动收集 ====================
    runner = RunnerCls(**runner_kwargs)
    runner.collect_and_save(config= config)


if __name__ == "__main__":
    args = get_args(
        custom_args= [
            {
                "name": "--teacher_prob",
                "type": float,
                "default": None,
                "help": "使用教师动作的概率（覆盖 config 中的 teacher_act_prob）。"
                        "0=完全学生探索, 1=完全教师示范, None=使用 config 默认值"
            },
            {
                "name": "--training_checkpoint_path",
                "type": str,
                "default": None,
                "help": (
                    "Exact student checkpoint for DAgger collection. This "
                    "allows P3 model_best.pt without renaming or copying it."
                ),
            },
            {
                "name": "--teacher_checkpoint_path",
                "type": str,
                "default": None,
                "help": (
                    "Override the privileged teacher checkpoint used for "
                    "DAgger labels and persist the resolved path in metadata."
                ),
            },
            {
                "name": "--student_belief_alpha",
                "type": float,
                "default": None,
                "help": (
                    "Override the DAgger student's internal belief-residual "
                    "alpha; P3.1 safe-state collection uses 0.0."
                ),
            },
            {
                "name": "--enable_torque_safety_projection",
                "action": "store_true",
                "default": False,
                "help": (
                    "Apply the deployable low-level PD target projection "
                    "after delay and motor randomization during collection."
                ),
            },
            {
                "name": "--torque_safety_scale",
                "type": float,
                "default": 0.90,
                "help": "Projected torque margin in (0, 1].",
            },
            {
                "name": "--hardware_velocity_margin",
                "type": float,
                "default": None,
                "help": (
                    "Override PhysX per-joint velocity limits to the Go2 "
                    "URDF hardware limits times this safety margin."
                ),
            },
            {
                "name": "--action_std",
                "type": float,
                "default": None,
                "help": "覆盖 rollout 时的动作采样标准差。None 表示使用模型自身的 std"
            },
            {
                "name": "--teacher_blend",
                "type": float,
                "default": None,
                "help": (
                    "每一步执行动作中的教师比例，范围 0~1；标签始终为纯教师动作。"
                    "设置后优先于按环境采样的 teacher_prob 执行掩码。"
                )
            },
            {
                "name": "--log",
                "action": "store_true",
                "help": "将 episode 统计数据记录到 tensorboard"
            },
            {
                "name": "--success_traj_only",
                "action": "store_true",
                "help": "只保留环境显式标记为成功的完整轨迹。BarrierTrack 中成功通常表示到达赛道终点。"
            },
            {
                "name": "--output_dir",
                "type": str,
                "default": None,
                "help": "数据集父目录。Leap DAgger 默认写入 logs/go2_leap_dagger_trajs_v1。"
            },
            {
                "name": "--target_trajectories",
                "type": int,
                "default": None,
                "help": "收集到指定完整轨迹数后自动停止。"
            },
            {
                "name": "--target_timesteps",
                "type": int,
                "default": None,
                "help": "收集到指定时序帧数后自动停止；与轨迹数同时给出时两者都需满足。"
            },
            {
                "name": "--nominal",
                "action": "store_true",
                "help": (
                    "Collect the formal nominal domain: disable friction, "
                    "mass, COM and motor randomization, fix reset state, "
                    "remove proprio latency and disable Perlin noise."
                ),
            },
            *[
                {
                    "name": "--disable_{}_randomization".format(axis),
                    "action": "store_true",
                    "default": False,
                    "help": (
                        "Dynamics curriculum: disable only {} randomization; "
                        "unspecified axes remain active."
                    ).format(label),
                }
                for axis, label in (
                    ("friction", "friction"),
                    ("mass", "base-mass"),
                    ("com", "center-of-mass"),
                    ("motor", "motor-strength"),
                )
            ],
            {
                "name": "--perlin_only",
                "action": "store_true",
                "help": "将 zScale 下限提高到 no_perlin_threshold，确保本批轨迹均含 Perlin 起伏。"
            },
            {
                "name": "--disable_perlin",
                "action": "store_true",
                "help": (
                    "关闭赛道内部和边界的 Perlin 起伏。加载旧学生 run "
                    "进行 DAgger 时也会在创建环境前应用。"
                ),
            },
            {
                "name": "--match_play",
                "action": "store_true",
                "help": (
                    "Match Jump teacher-data/evaluation conditions: 1.2 m/s, "
                    "terrain level 0, initial x=0.6 m, and no computer-side "
                    "target-position pre-clipping."
                ),
            },
            {
                "name": "--disable_proprio_latency",
                "action": "store_true",
                "help": "Run DAgger without proprioceptive latency.",
            },
            {
                "name": "--disable_camera_latency",
                "action": "store_true",
                "help": (
                    "Run DAgger with current depth refreshed every policy step."
                ),
            },
            {
                "name": "--gap_width_min",
                "type": float,
                "default": None,
                "help": (
                    "Override the minimum generated leap-gap width in "
                    "metres. The configured minimum is retained when omitted."
                ),
            },
            {
                "name": "--gap_width_max",
                "type": float,
                "default": None,
                "help": (
                    "Override the maximum generated leap-gap width in "
                    "metres. The configured maximum is retained when omitted."
                ),
            },
        ],
    )
    main(args)
