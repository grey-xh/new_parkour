#!/usr/bin/env python3
"""Evaluate Go2 leap/jump teacher and student policies.

The script intentionally does not depend on ``timeout_at_finished``.  It reads
the actual BarrierTrack geometry and marks an episode successful after the
robot has crossed the selected obstacle and reached a stable landing region.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import time
import types

import numpy as np

# Isaac Gym must be imported before torch.
np.float = np.float32
import isaacgym  # noqa: F401
from isaacgym.torch_utils import get_euler_xyz
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args
from legged_gym.utils.helpers import class_to_dict
from legged_gym.utils.task_registry import task_registry
from legged_gym.utils.terrain.compact_multi_gap_track import (
    required_sequence_block_length,
)
from rsl_rl.modules import build_actor_critic


DEFAULT_CHECKPOINT = os.path.join(
    LEGGED_GYM_ROOT_DIR,
    "logs",
    "leap_go2",
    "Jul03_17-07-06_Go2Leap",
    "model_22000.pt",
)

GAP_GEOMETRY_FIELDS = (
    "near_x", "near_y", "far_x", "far_y", "width", "depth", "heading"
)
EGO_MOTION_FIELDS = ("dx", "dy", "dz", "droll", "dpitch", "dyaw")


@contextmanager
def _preserve_global_rng_state():
    """Keep diagnostic policy construction from changing episode sampling."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _is_student_task(task_name):
    return (
        task_name == "go2_multi_gap_leap"
        or "distill" in task_name
        or "student" in task_name
        or "ttbe" in task_name
    )


def _wrapped_euler(base_quat):
    roll, pitch, yaw = get_euler_xyz(base_quat)
    two_pi = 2.0 * math.pi
    roll = torch.where(roll > math.pi, roll - two_pi, roll)
    pitch = torch.where(pitch > math.pi, pitch - two_pi, pitch)
    yaw = torch.where(yaw > math.pi, yaw - two_pi, yaw)
    return roll, pitch, yaw


def _disable_dynamics_randomization(env_cfg):
    domain_rand = env_cfg.domain_rand
    for name in (
        "randomize_friction",
        "randomize_base_mass",
        "randomize_com",
        "randomize_motor",
    ):
        if hasattr(domain_rand, name):
            setattr(domain_rand, name, False)


def _disable_dynamics_randomization_axis(env_cfg, axis):
    """Disable one dynamics-randomization axis for failure attribution."""
    attribute = {
        "friction": "randomize_friction",
        "mass": "randomize_base_mass",
        "com": "randomize_com",
        "motor": "randomize_motor",
    }[axis]
    if hasattr(env_cfg.domain_rand, attribute):
        setattr(env_cfg.domain_rand, attribute, False)


def _disable_initial_state_randomization(env_cfg):
    domain_rand = env_cfg.domain_rand
    domain_rand.init_base_pos_range = {"x": [0.4, 0.4], "y": [0.0, 0.0]}
    domain_rand.init_base_rot_range = {
        "roll": [0.0, 0.0],
        "pitch": [0.0, 0.0],
        "yaw": [0.0, 0.0],
    }
    if isinstance(getattr(domain_rand, "init_base_vel_range", None), dict):
        domain_rand.init_base_vel_range = {
            key: [0.0, 0.0] for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
    else:
        domain_rand.init_base_vel_range = [0.0, 0.0]
    domain_rand.init_dof_pos_ratio_range = [1.0, 1.0]
    domain_rand.init_dof_vel_range = [0.0, 0.0]


def _disable_proprioceptive_latency(env_cfg):
    if hasattr(env_cfg.sensor, "proprioception"):
        env_cfg.sensor.proprioception.latency_range = [0.0, 0.0]


def _disable_forward_camera_latency(env_cfg):
    if hasattr(env_cfg.sensor, "forward_camera"):
        env_cfg.sensor.forward_camera.latency_range = [0.0, 0.0]
        # Refresh on every policy step so this ablation represents a current
        # depth observation rather than a zero-latency but stale 10 Hz frame.
        env_cfg.sensor.forward_camera.refresh_duration = (
            env_cfg.sim.dt * env_cfg.control.decimation
        )


def _fix_forward_camera_mount(env_cfg):
    if not hasattr(env_cfg.sensor, "forward_camera"):
        return
    camera = env_cfg.sensor.forward_camera
    if isinstance(camera.position, dict):
        camera.position["std"] = [0.0, 0.0, 0.0]
    if isinstance(camera.rotation, dict):
        lower = camera.rotation["lower"]
        upper = camera.rotation["upper"]
        center = [(float(lo) + float(hi)) * 0.5 for lo, hi in zip(lower, upper)]
        camera.rotation["lower"] = center
        camera.rotation["upper"] = center
    if isinstance(camera.horizontal_fov, (tuple, list)):
        center_fov = sum(float(value) for value in camera.horizontal_fov) / len(
            camera.horizontal_fov
        )
        camera.horizontal_fov = [center_fov, center_fov]


def _disable_perlin_noise(env_cfg):
    if hasattr(env_cfg.terrain, "BarrierTrack_kwargs"):
        env_cfg.terrain.BarrierTrack_kwargs["add_perlin_noise"] = False
        env_cfg.terrain.BarrierTrack_kwargs["border_perlin_noise"] = False


def _set_nominal_domain(env_cfg):
    _disable_dynamics_randomization(env_cfg)
    _disable_initial_state_randomization(env_cfg)
    _disable_proprioceptive_latency(env_cfg)
    _disable_perlin_noise(env_cfg)


def configure_evaluation(env_cfg, args):
    if args.num_gaps is not None and args.num_gaps < 1:
        raise ValueError("--num_gaps/--num_obstacles must be at least 1")

    num_envs = args.num_envs if args.num_envs is not None else 1
    env_cfg.env.num_envs = num_envs
    env_cfg.env.episode_length_s = args.episode_length
    if args.seed is not None:
        env_cfg.seed = args.seed

    env_cfg.commands.resampling_time = 1.0e9
    env_cfg.commands.ranges.lin_vel_x = [args.command_velocity, args.command_velocity]
    env_cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    env_cfg.commands.ranges.ang_vel_yaw = [0.0, 0.0]

    env_cfg.terrain.curriculum = False
    env_cfg.terrain.max_init_terrain_level = 0
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = min(num_envs, env_cfg.terrain.num_cols)

    if not hasattr(env_cfg.terrain, "BarrierTrack_kwargs"):
        raise ValueError("Obstacle evaluation requires a BarrierTrack terrain")
    track_kwargs = env_cfg.terrain.BarrierTrack_kwargs
    is_compact_multi_gap = (
        getattr(env_cfg.terrain, "selected", None) == "CompactMultiGapTrack"
    )
    configured_options = list(track_kwargs.get("options", []))
    if "leap" in configured_options:
        obstacle_type = "leap"
    elif "jump" in configured_options:
        obstacle_type = "jump"
    else:
        raise ValueError(
            "Evaluation requires terrain options containing 'leap' or 'jump'; "
            f"got {configured_options}"
        )
    if is_compact_multi_gap:
        trained_sequence_count = int(track_kwargs["leap"]["sequence_count"])
        sequence_count = (
            trained_sequence_count
            if args.num_gaps is None
            else int(args.num_gaps)
        )
        track_kwargs["leap"]["sequence_count"] = sequence_count
        args.num_gaps = sequence_count
        sequence_spacing = track_kwargs["leap"]["sequence_spacing"]
        if isinstance(sequence_spacing, (tuple, list)):
            spacing_description = "{:.3f}--{:.3f} m (independent)".format(
                float(sequence_spacing[0]), float(sequence_spacing[1])
            )
        else:
            spacing_description = "{:.3f} m".format(float(sequence_spacing))
        print(
            "[INFO] native compact sequence: gaps={}, spacing={}"
            .format(sequence_count, spacing_description)
        )
        if sequence_count != trained_sequence_count:
            print(
                "[WARN] gap-count generalization audit: checkpoint task was "
                "trained with {} gaps, evaluation uses {} gaps"
                .format(trained_sequence_count, sequence_count)
            )
    else:
        if args.num_gaps is None:
            args.num_gaps = 1
        # BarrierTrack creates one starting block followed by
        # ``n_obstacles_per_track`` obstacle blocks. Restrict the obstacle
        # choices so --num_gaps N means N consecutive target obstacles.
        track_kwargs["options"] = [obstacle_type]
        track_kwargs["randomize_obstacle_order"] = True
        track_kwargs["n_obstacles_per_track"] = args.num_gaps
    if args.fixed_gap_width is not None and (
        args.min_gap_width is not None or args.max_gap_width is not None
    ):
        raise ValueError(
            "--fixed_gap_width cannot be combined with --min_gap_width/"
            "--max_gap_width"
        )
    if (args.min_gap_width is None) != (args.max_gap_width is None):
        raise ValueError(
            "--min_gap_width and --max_gap_width must be supplied together"
        )
    if args.min_gap_width is not None:
        if obstacle_type != "leap":
            raise ValueError("Gap width ranges are supported for leap only")
        if not 0.3 <= args.min_gap_width <= args.max_gap_width <= 0.8:
            raise ValueError(
                "Gap width range must satisfy 0.3 <= min <= max <= 0.8"
            )
        track_kwargs["leap"]["length"] = [
            float(args.min_gap_width), float(args.max_gap_width)
        ]
    if args.fixed_gap_width is not None:
        if obstacle_type != "leap":
            raise ValueError("--fixed_gap_width is currently supported for leap only")
        if not 0.3 <= args.fixed_gap_width <= 0.8:
            raise ValueError("--fixed_gap_width must be in [0.3, 0.8] metres")
        track_kwargs["leap"]["length"] = [
            float(args.fixed_gap_width), float(args.fixed_gap_width)
        ]
    if args.gap_spacing is not None:
        if obstacle_type != "leap":
            raise ValueError("--gap_spacing is currently supported for leap only")
        if not 0.15 <= args.gap_spacing <= 1.5:
            raise ValueError("--gap_spacing must be in [0.15, 1.5] metres")
        leap_kwargs = track_kwargs["leap"]
        if is_compact_multi_gap:
            configured_spacing = leap_kwargs["sequence_spacing"]
            requested_spacing = float(args.gap_spacing)
            if isinstance(configured_spacing, (tuple, list)):
                spacing_min, spacing_max = map(float, configured_spacing)
                if not spacing_min <= requested_spacing <= spacing_max:
                    raise ValueError(
                        "The registered compact task was trained with spacing "
                        "in [{:.3f}, {:.3f}] m; requested {:.3f} m"
                        .format(spacing_min, spacing_max, requested_spacing)
                    )
                # An explicit value is a fixed-geometry audit.  Omitting this
                # argument preserves independent random spacing generation.
                leap_kwargs["sequence_spacing"] = requested_spacing
                leap_kwargs["sequence_spacing_compact_probability"] = 0.0
                leap_kwargs["sequence_spacing_compact_range"] = None
                print(
                    "[INFO] fixed compact-spacing audit: {:.3f} m"
                    .format(requested_spacing)
                )
            else:
                configured_spacing = float(configured_spacing)
                if abs(configured_spacing - requested_spacing) > 1.0e-9:
                    raise ValueError(
                        "The registered compact task uses spacing={:.3f} m; "
                        "select the matching task instead of overriding it"
                        .format(configured_spacing)
                    )
        else:
            leap_kwargs["gap_spacing"] = float(args.gap_spacing)
        if hasattr(env_cfg, "auxiliary_supervision"):
            env_cfg.auxiliary_supervision.gap_spacing = float(args.gap_spacing)

    if is_compact_multi_gap:
        # A variable gap count changes the required sequence-block length.
        # Shift the reset position by the same amount so Gap1 remains at the
        # exact approach distance represented in the trained task.
        leap_kwargs = track_kwargs["leap"]
        width_cfg = leap_kwargs["length"]
        max_width = (
            max(map(float, width_cfg))
            if isinstance(width_cfg, (tuple, list))
            else float(width_cfg)
        )
        old_block_length = float(track_kwargs["track_block_length"])
        required_block_length = required_sequence_block_length(
            num_gaps=int(leap_kwargs["sequence_count"]),
            max_gap_width=max_width,
            gap_spacing=leap_kwargs["sequence_spacing"],
            initial_offset=float(leap_kwargs["sequence_initial_offset"]),
            landing_length=float(leap_kwargs["sequence_landing_length"]),
        )
        # Keep the trained block length when auditing fewer gaps.  Shrinking
        # it also shrinks BarrierTrack's leading flat block; preserving the
        # Gap1 approach would then move the robot behind the track border
        # (the one-Gap audit used to terminate every episode at step 1).
        # A larger-than-trained sequence still needs an expanded block.
        new_block_length = max(old_block_length, required_block_length)
        track_kwargs["track_block_length"] = new_block_length
        env_cfg.init_state.pos[0] += new_block_length - old_block_length
        print(
            "[INFO] compact block resized: {:.3f} -> {:.3f} m; "
            "Gap1 approach preserved"
            .format(old_block_length, new_block_length)
        )
    if args.compact_gap_layout:
        if is_compact_multi_gap:
            raise ValueError(
                "--compact_gap_layout is only for legacy go2_leap; the "
                "selected task already uses CompactMultiGapTrack"
            )
        if obstacle_type != "leap":
            raise ValueError("--compact_gap_layout is supported for leap only")
        if args.num_gaps < 2:
            raise ValueError("--compact_gap_layout requires --num_gaps >= 2")
        if args.gap_spacing is None:
            raise ValueError(
                "--compact_gap_layout requires an explicit --gap_spacing"
            )
        leap_lengths = track_kwargs["leap"]["length"]
        if isinstance(leap_lengths, (tuple, list)):
            min_length = float(min(leap_lengths))
            max_length = float(max(leap_lengths))
        else:
            min_length = max_length = float(leap_lengths)
        if abs(max_length - min_length) > 1.0e-9:
            raise ValueError(
                "--compact_gap_layout currently requires a fixed width; add "
                "--fixed_gap_width WIDTH. Independent random widths need a "
                "multi-Gap terrain generator that does not bind one Gap to "
                "each fixed-length block."
            )
        compact_block_length = max_length + float(args.gap_spacing)
        track_kwargs["track_block_length"] = compact_block_length
        track_kwargs["leap"]["initial_offset"] = float(args.gap_spacing)
        print(
            "[INFO] compact layout: fixed_gap_width={:.3f} m, "
            "gap_spacing={:.3f} m, track_block_length={:.3f} m, "
            "first_gap_offset={:.3f} m".format(
                max_length,
                float(args.gap_spacing),
                compact_block_length,
                float(args.gap_spacing),
            )
        )

    # Success is measured below from the actual gap geometry.
    env_cfg.termination.timeout_at_finished = False
    env_cfg.termination.timeout_at_border = True
    env_cfg.domain_rand.push_robots = False

    if args.match_play:
        # Match the conditions used by jump teacher playback and the clean BC
        # dataset. The explicit evaluator below still supplies episode endings
        # and a stable success criterion.
        env_cfg.terrain.max_init_terrain_level = 0
        env_cfg.domain_rand.init_base_pos_range = {
            "x": [0.6, 0.6],
            "y": [-0.05, 0.05],
        }
        if obstacle_type == "jump":
            # RobotFieldNoisy implements this pre-clipping stage whereas the
            # teacher's LeggedRobotField environment did not. Disable it so
            # evaluation uses the dynamics represented in the BC dataset.
            env_cfg.control.computer_clip_torque = False

    if hasattr(env_cfg.viewer, "debug_viz"):
        env_cfg.viewer.debug_viz = not args.headless
    for name in (
        "draw_measure_heights",
        "draw_height_measurements",
        "draw_volume_sample_points",
        "draw_sensors",
        "draw_sensor_readings",
    ):
        if hasattr(env_cfg.viewer, name):
            setattr(env_cfg.viewer, name, False)
    auto_show_depth = (
        not args.headless and num_envs == 1 and "distill" in args.task
    )
    if args.show_depth:
        if args.headless:
            raise ValueError("--show_depth requires a GUI run without --headless")
        if num_envs != 1:
            raise ValueError("--show_depth currently requires --num_envs 1")
    if args.show_depth or auto_show_depth:
        # Show the camera pose axes in the Isaac viewer and the exact
        # delayed, cropped, resized 48x64 tensor consumed by the student in a
        # live matplotlib window. A one-environment student GUI enables this
        # automatically, so the normal interactive command needs no extra
        # flag; --show_depth remains available as an explicit assertion.
        env_cfg.viewer.debug_viz = True
        env_cfg.viewer.draw_sensors = True
        env_cfg.viewer.draw_sensor_readings = True
        env_cfg.viewer.forward_depth_as_pointcloud = False
    if hasattr(env_cfg.terrain, "BarrierTrack_kwargs"):
        # Do not overlay the cyan/green wireframe boxes that mark the expected
        # leap volume. They are only a terrain-debug aid and can make the
        # physical gap look as though it contains an extra surface.
        env_cfg.terrain.BarrierTrack_kwargs["draw_virtual_terrain"] = False

    if args.nominal:
        _set_nominal_domain(env_cfg)
        if is_compact_multi_gap:
            # The compact stage's init_state.pos already places Gap1 at the
            # trained 2.4 m approach distance.  Do not add the legacy
            # evaluation-only +0.4 m reset offset on top of it.
            env_cfg.domain_rand.init_base_pos_range = {
                "x": [0.0, 0.0],
                "y": [0.0, 0.0],
            }
    else:
        if args.disable_dynamics_randomization:
            _disable_dynamics_randomization(env_cfg)
        for axis in ("friction", "mass", "com", "motor"):
            if getattr(args, "disable_{}_randomization".format(axis)):
                _disable_dynamics_randomization_axis(env_cfg, axis)
        if args.disable_initial_state_randomization:
            _disable_initial_state_randomization(env_cfg)
        if args.disable_proprio_latency:
            _disable_proprioceptive_latency(env_cfg)
        if args.disable_camera_latency:
            _disable_forward_camera_latency(env_cfg)
        if args.fixed_camera_pose:
            _fix_forward_camera_mount(env_cfg)
        if args.disable_perlin:
            _disable_perlin_noise(env_cfg)


def resolve_checkpoint(checkpoint_path):
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if not checkpoint.stem.startswith("model_"):
        raise ValueError("Checkpoint filename must have the form model_<iteration>.pt")
    try:
        checkpoint_number = int(checkpoint.stem.split("_")[-1])
    except ValueError:
        # Converted or named stage checkpoints (for example
        # model_25000_ttbe_init.pt) carry their true iteration in the file.
        # Use a harmless fallback until the checkpoint metadata is loaded.
        checkpoint_number = -1
    return checkpoint, checkpoint_number


def get_obstacle_geometry(env):
    terrain = env.terrain
    if hasattr(terrain, "get_compact_gap_geometry"):
        near, far, width, depth = terrain.get_compact_gap_geometry(
            env.terrain_levels, env.terrain_types
        )
        return "leap", near, far, width, depth
    if not hasattr(terrain, "track_info_map"):
        raise RuntimeError("The selected terrain does not expose BarrierTrack.track_info_map")
    configured_options = list(
        env.cfg.terrain.BarrierTrack_kwargs.get("options", [])
    )
    if len(configured_options) != 1 or configured_options[0] not in ("leap", "jump"):
        raise RuntimeError(
            "Evaluation terrain must contain exactly one supported obstacle; "
            f"got {configured_options}"
        )
    obstacle_type = configured_options[0]
    obstacle_id = terrain.track_options_id_dict[obstacle_type]
    track_infos = terrain.track_info_map[env.terrain_levels, env.terrain_types]
    obstacle_mask = track_infos[:, :, 0].to(torch.long) == obstacle_id
    if not torch.all(obstacle_mask.any(dim=1)):
        missing = (~obstacle_mask.any(dim=1)).nonzero(as_tuple=False).flatten().tolist()
        raise RuntimeError(
            f"No {obstacle_type} obstacle found for environments: {missing}"
        )

    obstacle_counts = obstacle_mask.sum(dim=1)
    if not torch.all(obstacle_counts == obstacle_counts[0]):
        raise RuntimeError(
            "All evaluation environments must contain the same number of obstacles; "
            f"got {obstacle_counts.tolist()}"
        )
    num_obstacles = int(obstacle_counts[0].item())
    block_grid = torch.arange(
        track_infos.shape[1], device=env.device
    ).unsqueeze(0).expand(env.num_envs, -1)
    block_indices = block_grid[obstacle_mask].reshape(env.num_envs, num_obstacles)
    obstacle_infos = track_infos[obstacle_mask].reshape(
        env.num_envs, num_obstacles, track_infos.shape[-1]
    )
    parameter_0 = obstacle_infos[:, :, 1]
    parameter_1 = obstacle_infos[:, :, 2]
    obstacle_starts = block_indices.to(torch.float32) * terrain.env_block_length
    if hasattr(terrain, "block_obstacle_start_offset_map"):
        obstacle_starts = obstacle_starts + terrain.block_obstacle_start_offset_map[
            env.terrain_levels.unsqueeze(-1),
            env.terrain_types.unsqueeze(-1),
            block_indices,
        ]
    # For leap, parameter_0 is the physical gap length and therefore defines
    # its far edge. For jump, parameter_0 is the ledge depth metadata; the
    # acceptance position is read separately from termination.success_pos_x.
    obstacle_ends = obstacle_starts + parameter_0
    return (
        obstacle_type,
        obstacle_starts,
        obstacle_ends,
        parameter_0,
        parameter_1,
    )


def action_targets(env, actions):
    scale = env.cfg.control.action_scale
    if torch.is_tensor(scale):
        scaled = actions * scale.to(env.device)
    else:
        scaled = actions * float(scale)
    if env.cfg.control.control_type == "P":
        return scaled + env.default_dof_pos
    return scaled


class TeacherEvaluator:
    def __init__(self, env, actor_critic, args, checkpoint, output_dir):
        self.env = env
        self.actor_critic = actor_critic
        self.args = args
        self.checkpoint = checkpoint
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        (
            self.obstacle_type,
            self.all_gap_starts,
            self.all_gap_ends,
            self.all_gap_lengths,
            self.all_gap_depths,
        ) = get_obstacle_geometry(env)
        self.num_gaps = self.all_gap_lengths.shape[1]
        # A multi-gap episode succeeds only after the last gap has been
        # crossed and the same stable-landing test used by single-gap
        # evaluation has passed. Existing scalar telemetry fields therefore
        # refer to the final (acceptance-target) gap.
        self.gap_starts = self.all_gap_starts[:, -1]
        self.gap_ends = self.all_gap_ends[:, -1]
        self.gap_lengths = self.all_gap_lengths[:, -1]
        self.gap_depths = self.all_gap_depths[:, -1]
        if self.obstacle_type == "leap":
            self.success_pos_x = self.gap_ends + self.args.landing_margin
        else:
            if self.args.success_pos_x is not None:
                jump_success_x = float(self.args.success_pos_x)
                self.success_pos_x = torch.full_like(
                    self.gap_starts,
                    jump_success_x,
                )
            elif hasattr(env.cfg.termination, "success_pos_x"):
                self.success_pos_x = torch.full_like(
                    self.gap_starts,
                    float(env.cfg.termination.success_pos_x),
                )
            else:
                # The jump teacher task predates an explicit success field.
                # Use the same one-metre landing region that the jump
                # distillation collector/config uses (2.4 + 1.0 = 3.4 m for
                # the current single-obstacle course), instead of the track
                # border where stable steps can never accumulate.
                self.success_pos_x = self.gap_starts + 1.0
        self.num_envs = env.num_envs
        self.device = env.device
        self.joint_names = list(env.dof_names)

        self.stable_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.passed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Evaluation-only phase labels. These never enter the policy; they
        # separate a Gap2-control failure from a failure to reach the platform
        # after Gap1, which is essential for P3 causal admission.
        self.gap_clearance_margin = 0.05
        self.gap_cleared = torch.zeros(
            self.num_envs, self.num_gaps, dtype=torch.bool, device=self.device
        )
        self.gap1_platform_stable_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.gap1_platform_stable = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.gap2_approached = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.episode_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.episode_rewards = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.max_pos_x = torch.full(
            (self.num_envs,), -torch.inf, dtype=torch.float32, device=self.device
        )
        self.min_base_z = torch.full(
            (self.num_envs,), torch.inf, dtype=torch.float32, device=self.device
        )
        self.max_abs_roll = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.max_abs_pitch = torch.zeros_like(self.max_abs_roll)
        self.max_abs_dof_vel = torch.zeros_like(self.max_abs_roll)
        self.max_abs_torque = torch.zeros_like(self.max_abs_roll)
        self.max_abs_action = torch.zeros_like(self.max_abs_roll)
        self.dof_pos_limit_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.dof_vel_limit_steps = torch.zeros_like(self.dof_pos_limit_steps)
        self.torque_limit_steps = torch.zeros_like(self.dof_pos_limit_steps)
        self.action_limit_steps = torch.zeros_like(self.dof_pos_limit_steps)
        self._limit_current_streak = {
            name: torch.zeros_like(self.dof_pos_limit_steps)
            for name in ("dof_pos", "dof_vel", "torque", "action")
        }
        self._limit_max_streak = {
            name: torch.zeros_like(self.dof_pos_limit_steps)
            for name in ("dof_pos", "dof_vel", "torque", "action")
        }
        self.episode_number = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        self.completed = 0
        self.successes = 0
        self.global_step = 0
        self.episode_records = []
        self.shadow_action_equivalence_exact = True
        self.shadow_action_max_abs_diff = 0.0
        self.reason_counts = Counter()
        self.plot_rows = []
        self._telemetry_file = None
        self._telemetry_writer = None
        self._episode_file = None
        self._episode_writer = None
        self._module_audit_file = None
        self._module_audit_writer = None
        self._open_logs()

    def _open_logs(self):
        telemetry_path = self.output_dir / "proprioception.csv"
        self._telemetry_file = telemetry_path.open("w", newline="")
        scalar_fields = [
            "global_step",
            "sim_time_s",
            "env_id",
            "env_episode",
            "episode_time_s",
            "relative_x",
            "base_z",
            "roll",
            "pitch",
            "yaw",
            "base_vel_x",
            "base_vel_y",
            "base_vel_z",
            "base_ang_vel_x",
            "base_ang_vel_y",
            "base_ang_vel_z",
            "command_x",
            "gap_start",
            "gap_end",
            "gap_length",
            "gap_depth",
            "foot_contacts",
            "reward",
            "done",
            "passed_after_step",
        ]
        joint_fields = []
        for prefix in ("dof_pos", "dof_vel", "action", "dof_target", "torque"):
            joint_fields.extend(f"{prefix}_{name}" for name in self.joint_names)
        self._telemetry_writer = csv.DictWriter(
            self._telemetry_file, fieldnames=scalar_fields + joint_fields
        )
        self._telemetry_writer.writeheader()

        episode_fields = [
            "episode",
            "env_id",
            "env_episode",
            "success",
            "termination_reason",
            "steps",
            "duration_s",
            "total_reward",
            "gap_length",
            "gap_depth",
            "max_relative_x",
            "min_base_z",
            "max_abs_roll",
            "max_abs_pitch",
            "max_abs_dof_vel",
            "max_abs_torque",
            "max_abs_action",
            "dof_pos_limit_steps",
            "dof_pos_limit_fraction",
            "dof_pos_limit_max_streak",
            "dof_vel_limit_steps",
            "dof_vel_limit_fraction",
            "dof_vel_limit_max_streak",
            "torque_limit_steps",
            "torque_limit_fraction",
            "torque_limit_max_streak",
            "action_limit_steps",
            "action_limit_fraction",
            "action_limit_max_streak",
            "gap1_cleared",
            "gap1_platform_stable",
            "gap2_approached",
            "gap2_cleared",
        ]
        self._episode_file = (self.output_dir / "episodes.csv").open(
            "w", newline=""
        )
        self._episode_writer = csv.DictWriter(
            self._episode_file, fieldnames=episode_fields
        )
        self._episode_writer.writeheader()

        if (
            hasattr(self.actor_critic, "get_auxiliary_predictions")
            and hasattr(self.env, "get_auxiliary_supervision")
        ):
            audit_fields = [
                "global_step", "sim_time_s", "env_id", "env_episode",
                "episode_time_s", "depth_is_new_pred", "depth_is_new_gt",
                "depth_latent_change_max", "observed_new_frame",
                "retired_gap_count", "matched_translation_dynamics_safe",
                "gap_retirement_event_valid",
                "depth_frame_age_pred", "depth_frame_age_gt", "depth_frame_id",
                "base_height_pred", "base_height_gt",
                "visual_height_mean", "visual_height_std",
                "visual_height_min", "visual_height_max",
                "visual_height_confidence_mean",
                "visual_height_confidence_max",
                "depth_input_min", "depth_input_max", "depth_input_mean",
                "interval_presence", "interval_near_x", "interval_far_x",
                "visual_gap_pixels", "visual_gap_x_mean",
                "visual_gap_x_min", "visual_gap_x_max",
                "height_gt_mean", "height_gt_std",
                "height_gt_min", "height_gt_max",
                "height_gt_gap_pixels", "height_gt_gap_x_mean",
                "height_gt_gap_x_min", "height_gt_gap_x_max",
                "visual_height_mae", "terrain_latent_mae",
                "belief_fusion_alpha_internal",
                "belief_reliability", "belief_phase_gate",
                "belief_residual_norm",
                "gap1_phase_adapter_alpha",
                "gap1_phase_residual_scale",
                "gap1_phase_reliability", "gap1_phase_gate",
                "gap1_phase_residual_norm",
            ]
            for slot in range(int(self.actor_critic.max_gap_slots)):
                audit_fields.extend((
                    f"interval_{slot}_presence",
                    f"interval_{slot}_near_x",
                    f"interval_{slot}_far_x",
                ))
            for source in (
                "visual_confidence", "visual_residual",
                "memory_residual", "fused_residual", "gt_residual",
            ):
                audit_fields.extend(
                    f"{source}_row_{index}" for index in range(21)
                )
            for source in (
                "ego_motion_pred", "ego_motion_learned",
                "ego_motion_used", "ego_motion_gt",
            ):
                audit_fields.extend(
                    f"{source}_{field}" for field in EGO_MOTION_FIELDS
                )
            audit_fields.extend(
                f"motion_uncertainty_{field}" for field in EGO_MOTION_FIELDS
            )
            for source in ("contact_probability", "contact_gt"):
                audit_fields.extend(f"{source}_foot_{index}" for index in range(4))
            for slot in range(int(self.actor_critic.max_gap_slots)):
                prefix = f"gap_{slot}"
                audit_fields.extend((
                    f"{prefix}_valid_gt", f"{prefix}_future_gt",
                    f"{prefix}_visible_gt", f"{prefix}_visual_confidence",
                    f"{prefix}_memory_confidence", f"{prefix}_fused_confidence",
                    f"{prefix}_gate", f"{prefix}_course_index",
                    f"{prefix}_track_state",
                    f"{prefix}_matched_translation_applied",
                ))
                for source in ("visual", "memory", "fused", "gt"):
                    audit_fields.extend(
                        f"{prefix}_{source}_{field}"
                        for field in GAP_GEOMETRY_FIELDS
                    )
            audit_fields.extend(f"action_{name}" for name in self.joint_names)
            self._module_audit_file = (
                self.output_dir / "module_audit.csv"
            ).open("w", newline="")
            self._module_audit_writer = csv.DictWriter(
                self._module_audit_file, fieldnames=audit_fields
            )
            self._module_audit_writer.writeheader()

    def _state_snapshot(self, actions, auxiliary_supervision=None):
        env = self.env
        roll, pitch, yaw = _wrapped_euler(env.base_quat)
        rel_pos = env.root_states[:, :3] - env.env_origins
        contacts = (
            env.contact_forces[:, env.feet_indices, 2] > self.args.contact_force
        ).sum(dim=1)

        self.max_pos_x = torch.maximum(self.max_pos_x, rel_pos[:, 0])
        self.min_base_z = torch.minimum(self.min_base_z, rel_pos[:, 2])
        self.max_abs_roll = torch.maximum(self.max_abs_roll, torch.abs(roll))
        self.max_abs_pitch = torch.maximum(self.max_abs_pitch, torch.abs(pitch))
        self.max_abs_dof_vel = torch.maximum(
            self.max_abs_dof_vel, torch.abs(env.dof_vel).amax(dim=1)
        )
        self.max_abs_action = torch.maximum(
            self.max_abs_action, torch.abs(actions).amax(dim=1)
        )

        snapshot = {
            "roll": roll.detach().clone(),
            "pitch": pitch.detach().clone(),
            "yaw": yaw.detach().clone(),
            "rel_pos": rel_pos.detach().clone(),
            "base_vel": env.base_lin_vel.detach().clone(),
            "base_ang_vel": env.base_ang_vel.detach().clone(),
            "contacts": contacts.detach().clone(),
            "dof_pos": env.dof_pos.detach().clone(),
            "dof_vel": env.dof_vel.detach().clone(),
            "actions": actions.detach().clone(),
            "targets": action_targets(env, actions).detach().clone(),
        }
        if auxiliary_supervision is not None:
            snapshot["module_supervision"] = {
                name: value.detach().clone()
                for name, value in auxiliary_supervision.items()
            }
        if hasattr(self.actor_critic, "get_auxiliary_predictions"):
            predictions = self.actor_critic.get_auxiliary_predictions()
            if predictions:
                snapshot["module_predictions"] = {
                    name: value.detach().clone()
                    for name, value in predictions.items()
                }
        return snapshot

    def _write_module_audit(self, snapshot, env_id=None):
        if self._module_audit_writer is None:
            return
        pred = snapshot.get("module_predictions")
        target = snapshot.get("module_supervision")
        if pred is None or target is None:
            return
        if env_id is None and self.args.module_audit_all_envs:
            for audit_env_id in range(self.num_envs):
                self._write_module_audit(snapshot, env_id=audit_env_id)
            return
        if env_id is None:
            env_id = self.args.log_env_id
        if env_id < 0 or env_id >= self.num_envs:
            return

        def scalar(tensor, *indices):
            return tensor[(env_id,) + indices].item()

        row = {
            "global_step": self.global_step,
            "sim_time_s": self.global_step * self.env.dt,
            "env_id": env_id,
            "env_episode": int(self.episode_number[env_id].item()),
            "episode_time_s": (
                int(self.episode_steps[env_id].item()) * self.env.dt
            ),
            "depth_is_new_pred": scalar(pred["depth_is_new"], 0),
            "depth_is_new_gt": int(scalar(target["depth_is_new"], 0)),
            "depth_latent_change_max": scalar(
                pred.get("depth_latent_change_max"), 0
            ),
            "observed_new_frame": int(
                scalar(pred.get("observed_new_frame"), 0)
            ),
            "depth_frame_age_pred": scalar(pred["depth_frame_age"], 0),
            "depth_frame_age_gt": scalar(target["depth_frame_age"], 0),
            "depth_frame_id": int(scalar(target["depth_frame_id"], 0)),
            "base_height_pred": scalar(pred["base_height"], 0),
            "base_height_gt": scalar(target["base_height_gt"], 0),
            "retired_gap_count": int(scalar(pred["retired_gap_count"], 0)),
            "matched_translation_dynamics_safe": int(scalar(
                pred["matched_translation_dynamics_safe"], 0
            )),
            "gap_retirement_event_valid": int(scalar(
                pred["gap_retirement_event_valid"], 0
            )),
        }
        if "belief_reliability" in pred:
            row.update({
                "belief_fusion_alpha_internal": scalar(
                    pred["belief_fusion_alpha"], 0
                ),
                "belief_reliability": scalar(
                    pred["belief_reliability"], 0
                ),
                "belief_phase_gate": scalar(
                    pred["belief_phase_gate"], 0
                ),
                "belief_residual_norm": pred[
                    "belief_residual"
                ][env_id].norm().item(),
                "gap1_phase_adapter_alpha": scalar(
                    pred["gap1_phase_adapter_alpha"], 0
                ),
                "gap1_phase_residual_scale": scalar(
                    pred["gap1_phase_residual_scale"], 0
                ),
                "gap1_phase_reliability": scalar(
                    pred["gap1_phase_reliability"], 0
                ),
                "gap1_phase_gate": scalar(
                    pred["gap1_phase_gate"], 0
                ),
                "gap1_phase_residual_norm": pred[
                    "gap1_phase_residual"
                ][env_id].norm().item(),
            })
        if "height_measurements_gt" in target and "terrain_latent_gt" in target:
            visual_height = pred["visual_height_measurements"][env_id]
            height_gt = target["height_measurements_gt"][env_id]
            visual_latent = self.actor_critic.analytic_height_encoder(
                visual_height.unsqueeze(0)
            ).squeeze(0)
            terrain_latent_gt = target["terrain_latent_gt"][env_id]
            confidence = pred["visual_height_confidence"][env_id]
            visual_gap_mask = (
                confidence
                > self.actor_critic.visual_height_confidence_threshold
            )
            baseline = (
                target["base_height_gt"][env_id, 0]
                + self.actor_critic.height_measurements_offset
            ).clamp(-1.0, 1.0) * self.actor_critic.height_measurements_scale
            gt_gap_mask = (height_gt - baseline) > 0.25
            grid_x = self.actor_critic.height_measurement_grid[:, 0]

            def mask_stats(mask):
                count = int(mask.sum().item())
                if count == 0:
                    return count, math.nan, math.nan, math.nan
                active_x = grid_x[mask]
                return (
                    count,
                    active_x.mean().item(),
                    active_x.min().item(),
                    active_x.max().item(),
                )

            visual_count, visual_x_mean, visual_x_min, visual_x_max = (
                mask_stats(visual_gap_mask)
            )
            gt_count, gt_x_mean, gt_x_min, gt_x_max = mask_stats(gt_gap_mask)
            row.update({
                "visual_height_mean": visual_height.mean().item(),
                "visual_height_std": visual_height.std(unbiased=False).item(),
                "visual_height_min": visual_height.min().item(),
                "visual_height_max": visual_height.max().item(),
                "visual_height_confidence_mean": pred[
                    "visual_height_confidence"
                ][env_id].mean().item(),
                "visual_height_confidence_max": pred[
                    "visual_height_confidence"
                ][env_id].max().item(),
                "visual_gap_pixels": visual_count,
                "visual_gap_x_mean": visual_x_mean,
                "visual_gap_x_min": visual_x_min,
                "visual_gap_x_max": visual_x_max,
                "height_gt_mean": height_gt.mean().item(),
                "height_gt_std": height_gt.std(unbiased=False).item(),
                "height_gt_min": height_gt.min().item(),
                "height_gt_max": height_gt.max().item(),
                "height_gt_gap_pixels": gt_count,
                "height_gt_gap_x_mean": gt_x_mean,
                "height_gt_gap_x_min": gt_x_min,
                "height_gt_gap_x_max": gt_x_max,
                "visual_height_mae": torch.abs(
                    visual_height - height_gt
                ).mean().item(),
                "terrain_latent_mae": torch.abs(
                    visual_latent - terrain_latent_gt
                ).mean().item(),
            })
            if "depth_input_min" in pred:
                row.update({
                    "depth_input_min": pred["depth_input_min"][env_id].item(),
                    "depth_input_max": pred["depth_input_max"][env_id].item(),
                    "depth_input_mean": pred["depth_input_mean"][env_id].item(),
                })
            interval_raw = pred.get("gap_interval_raw")
            if interval_raw is not None:
                interval = interval_raw[env_id]
                candidates = interval.reshape(-1, 4)
                interval_near = -0.5 + 3.0 * torch.sigmoid(candidates[0, 1])
                row.update({
                    "interval_presence": torch.sigmoid(candidates[0, 0]).item(),
                    "interval_near_x": interval_near.item(),
                    "interval_far_x": (
                        interval_near
                        + 0.2 + 0.7 * torch.sigmoid(candidates[0, 2])
                    ).item(),
                })
                for slot in range(min(
                    candidates.shape[0], int(self.actor_critic.max_gap_slots)
                )):
                    candidate = candidates[slot]
                    near = -0.5 + 3.0 * torch.sigmoid(candidate[1])
                    row.update({
                        f"interval_{slot}_presence": torch.sigmoid(
                            candidate[0]
                        ).item(),
                        f"interval_{slot}_near_x": near.item(),
                        f"interval_{slot}_far_x": (
                            near + 0.2 + 0.7 * torch.sigmoid(candidate[2])
                        ).item(),
                    })
            height_sources = {
                "visual_confidence": confidence.reshape(21, 11).mean(dim=-1),
                "visual_residual": pred["visual_height_residual"][env_id]
                    .reshape(21, 11).mean(dim=-1),
                "memory_residual": pred["memory_height_residual"][env_id]
                    .reshape(21, 11).mean(dim=-1),
                "fused_residual": pred["fused_height_residual"][env_id]
                    .reshape(21, 11).mean(dim=-1),
                "gt_residual": (height_gt - baseline).clamp_min(0.0)
                    .reshape(21, 11).mean(dim=-1),
            }
            for source, values in height_sources.items():
                for index in range(21):
                    row[f"{source}_row_{index}"] = values[index].item()
        vector_sources = {
            "ego_motion_pred": pred["ego_motion"],
            "ego_motion_learned": pred["learned_ego_motion"],
            "ego_motion_used": pred.get(
                "propagation_ego_motion", pred["ego_motion"]
            ),
            "ego_motion_gt": target["ego_motion_gt"],
            "motion_uncertainty": pred["motion_uncertainty"],
        }
        for source, tensor in vector_sources.items():
            for index, field in enumerate(EGO_MOTION_FIELDS):
                row[f"{source}_{field}"] = scalar(tensor, index)
        for index in range(4):
            row[f"contact_probability_foot_{index}"] = scalar(
                pred["contact_probability"], index
            )
            row[f"contact_gt_foot_{index}"] = int(
                scalar(target["contact_state_gt"], index)
            )
        for slot in range(int(self.actor_critic.max_gap_slots)):
            prefix = f"gap_{slot}"
            row[f"{prefix}_valid_gt"] = int(
                scalar(target["gap_valid_gt"], slot)
            )
            row[f"{prefix}_future_gt"] = int(
                scalar(target["gap_future_gt"], slot)
            )
            row[f"{prefix}_visible_gt"] = int(
                scalar(target["gap_visible_gt"], slot)
            )
            row[f"{prefix}_visual_confidence"] = scalar(
                pred["visual_confidence"], slot
            )
            row[f"{prefix}_memory_confidence"] = scalar(
                pred["propagated_confidence"], slot
            )
            row[f"{prefix}_fused_confidence"] = scalar(
                pred["fused_confidence"], slot
            )
            row[f"{prefix}_gate"] = scalar(pred["reliability_gate"], slot)
            row[f"{prefix}_course_index"] = int(
                scalar(pred["gap_course_index"], slot)
            )
            row[f"{prefix}_track_state"] = int(
                scalar(pred["gap_track_state"], slot)
            )
            row[f"{prefix}_matched_translation_applied"] = int(
                scalar(pred["matched_translation_applied"], slot)
            )
            geometry_sources = {
                "visual": pred["visual_gap"],
                "memory": pred["propagated_gap"],
                "fused": pred["fused_gap"],
                "gt": target["gap_geometry_gt"],
            }
            for source, tensor in geometry_sources.items():
                for index, field in enumerate(GAP_GEOMETRY_FIELDS):
                    row[f"{prefix}_{source}_{field}"] = scalar(
                        tensor, slot, index
                    )
        for index, name in enumerate(self.joint_names):
            row[f"action_{name}"] = scalar(snapshot["actions"], index)
        self._module_audit_writer.writerow(row)
        if self.global_step % 100 == 0:
            self._module_audit_file.flush()

    def update_success(self, dones):
        env = self.env
        roll, pitch, _ = _wrapped_euler(env.base_quat)
        rel_pos = env.root_states[:, :3] - env.env_origins
        contacts = (
            env.contact_forces[:, env.feet_indices, 2] > self.args.contact_force
        ).sum(dim=1)
        in_landing_region = rel_pos[:, 0] >= self.success_pos_x
        stable = (
            in_landing_region
            & (rel_pos[:, 2] >= self.args.min_base_height)
            & (rel_pos[:, 2] <= self.args.max_base_height)
            & (torch.abs(roll) <= self.args.max_landing_roll)
            & (torch.abs(pitch) <= self.args.max_landing_pitch)
            & (contacts >= self.args.min_foot_contacts)
            & (~dones)
        )
        self.stable_steps = torch.where(
            stable, self.stable_steps + 1, torch.zeros_like(self.stable_steps)
        )
        newly_passed = (self.stable_steps >= self.args.stable_steps) & (~self.passed)
        self.passed |= newly_passed

        for env_id in newly_passed.nonzero(as_tuple=False).flatten().tolist():
            print(
                f"[PASS] env={env_id:03d} "
                f"episode={int(self.episode_number[env_id].item())} "
                f"{self.obstacle_type}={self.gap_lengths[env_id].item():.3f} m "
                f"x={rel_pos[env_id, 0].item():.3f} m"
            )

    def _update_phase_progress(self, snapshot):
        """Maintain audit-only milestones for a compact multi-Gap course."""
        rel_x = snapshot["rel_pos"][:, 0]
        self.gap_cleared |= (
            rel_x.unsqueeze(-1)
            >= self.all_gap_ends + self.gap_clearance_margin
        )
        if self.num_gaps < 2:
            return
        roll, pitch = snapshot["roll"], snapshot["pitch"]
        stable = (
            (snapshot["rel_pos"][:, 2] >= self.args.min_base_height)
            & (snapshot["rel_pos"][:, 2] <= self.args.max_base_height)
            & (torch.abs(roll) <= self.args.max_landing_roll)
            & (torch.abs(pitch) <= self.args.max_landing_pitch)
            & (snapshot["contacts"] >= self.args.min_foot_contacts)
        )
        on_gap1_platform = (
            (rel_x >= self.all_gap_ends[:, 0] + self.gap_clearance_margin)
            & (rel_x <= self.all_gap_starts[:, 1] - self.gap_clearance_margin)
        )
        platform_stable = on_gap1_platform & stable
        self.gap1_platform_stable_steps = torch.where(
            platform_stable,
            self.gap1_platform_stable_steps + 1,
            torch.zeros_like(self.gap1_platform_stable_steps),
        )
        self.gap1_platform_stable |= (
            self.gap1_platform_stable_steps >= self.args.stable_steps
        )
        self.gap2_approached |= (
            self.gap1_platform_stable
            & (rel_x >= self.all_gap_starts[:, 1] - 0.25)
        )

    def _write_telemetry(self, snapshot, actions, rewards, dones):
        env = self.env
        torques = env.substep_torques.mean(dim=1)
        self.max_abs_torque = torch.maximum(
            self.max_abs_torque, torch.abs(env.substep_torques).amax(dim=(1, 2))
        )
        # Count a hard-limit contact once per 50 Hz control step even if
        # several joints or physics substeps saturate.  The longest streak
        # distinguishes a brief impact peak from sustained limit riding.
        soft_position_limits = env.dof_pos_limits.to(self.device)
        soft_position_scale = float(env.cfg.rewards.soft_dof_pos_limit)
        if not 0.0 < soft_position_scale <= 1.0:
            raise ValueError("soft_dof_pos_limit must be in (0, 1]")
        position_mid = soft_position_limits.mean(dim=1)
        hard_position_half_range = (
            soft_position_limits[:, 1] - soft_position_limits[:, 0]
        ) / (2.0 * soft_position_scale)
        position_limits = torch.stack((
            position_mid - hard_position_half_range,
            position_mid + hard_position_half_range,
        ), dim=1)
        position_hit = (
            (snapshot["dof_pos"] <= position_limits[:, 0] + 1.0e-4)
            | (snapshot["dof_pos"] >= position_limits[:, 1] - 1.0e-4)
        ).any(dim=1)
        velocity_limits = env.dof_vel_limits.to(self.device)
        velocity_hit = (
            torch.abs(snapshot["dof_vel"])
            >= velocity_limits.unsqueeze(0) * 0.999
        ).any(dim=1)
        torque_limits = env.torque_limits.to(self.device)
        torque_hit = (
            torch.abs(env.substep_torques)
            >= torque_limits.view(1, 1, -1) * 0.999
        ).any(dim=(1, 2))
        action_clip = float(env.cfg.normalization.clip_actions)
        action_hit = (
            torch.abs(actions) >= action_clip * 0.999
        ).any(dim=1)
        for name, hit in {
            "dof_pos": position_hit,
            "dof_vel": velocity_hit,
            "torque": torque_hit,
            "action": action_hit,
        }.items():
            counter = getattr(self, f"{name}_limit_steps")
            counter += hit.to(counter.dtype)
            current = self._limit_current_streak[name]
            current.copy_(torch.where(hit, current + 1, torch.zeros_like(current)))
            self._limit_max_streak[name] = torch.maximum(
                self._limit_max_streak[name], current
            )

        env_id = self.args.log_env_id
        if env_id < 0 or env_id >= self.num_envs:
            return

        row = {
            "global_step": self.global_step,
            "sim_time_s": self.global_step * env.dt,
            "env_id": env_id,
            "env_episode": int(self.episode_number[env_id].item()),
            "episode_time_s": int(self.episode_steps[env_id].item()) * env.dt,
            "relative_x": snapshot["rel_pos"][env_id, 0].item(),
            "base_z": snapshot["rel_pos"][env_id, 2].item(),
            "roll": snapshot["roll"][env_id].item(),
            "pitch": snapshot["pitch"][env_id].item(),
            "yaw": snapshot["yaw"][env_id].item(),
            "base_vel_x": snapshot["base_vel"][env_id, 0].item(),
            "base_vel_y": snapshot["base_vel"][env_id, 1].item(),
            "base_vel_z": snapshot["base_vel"][env_id, 2].item(),
            "base_ang_vel_x": snapshot["base_ang_vel"][env_id, 0].item(),
            "base_ang_vel_y": snapshot["base_ang_vel"][env_id, 1].item(),
            "base_ang_vel_z": snapshot["base_ang_vel"][env_id, 2].item(),
            "command_x": env.commands[env_id, 0].item(),
            "gap_start": self.gap_starts[env_id].item(),
            "gap_end": self.gap_ends[env_id].item(),
            "gap_length": self.gap_lengths[env_id].item(),
            "gap_depth": self.gap_depths[env_id].item(),
            "foot_contacts": int(snapshot["contacts"][env_id].item()),
            "reward": rewards[env_id].item(),
            "done": int(dones[env_id].item()),
            "passed_after_step": int(self.passed[env_id].item()),
        }
        for index, name in enumerate(self.joint_names):
            row[f"dof_pos_{name}"] = snapshot["dof_pos"][env_id, index].item()
            row[f"dof_vel_{name}"] = snapshot["dof_vel"][env_id, index].item()
            row[f"action_{name}"] = actions[env_id, index].item()
            row[f"dof_target_{name}"] = snapshot["targets"][env_id, index].item()
            row[f"torque_{name}"] = torques[env_id, index].item()
        self._telemetry_writer.writerow(row)

        if len(self.plot_rows) < self.args.max_plot_steps:
            self.plot_rows.append(row)
        if self.global_step % 100 == 0:
            self._telemetry_file.flush()

    def _termination_reason(self, env_id):
        if self.passed[env_id]:
            return f"passed_{self.obstacle_type}"
        if bool(self.env.time_out_buf[env_id].item()):
            return "timeout_or_border_before_pass"
        return "fall_or_safety_termination"

    def finish_episodes(self, dones, infos):
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if len(done_ids) == 0:
            return

        terminal_pos_x = None
        episode_info = infos.get("episode", {}) if isinstance(infos, dict) else {}
        task_successes = (
            infos.get("successes") if isinstance(infos, dict) else None
        )
        if "pos_x" in episode_info:
            terminal_pos_x = _to_numpy(episode_info["pos_x"]).reshape(-1)

        for done_offset, env_id_tensor in enumerate(done_ids):
            if self.completed >= self.args.episodes:
                break
            env_id = int(env_id_tensor.item())
            if terminal_pos_x is not None and done_offset < len(terminal_pos_x):
                self.max_pos_x[env_id] = torch.maximum(
                    self.max_pos_x[env_id],
                    torch.tensor(
                        terminal_pos_x[done_offset],
                        device=self.device,
                        dtype=self.max_pos_x.dtype,
                    ),
                )
            self.gap_cleared[env_id] |= (
                self.max_pos_x[env_id]
                >= self.all_gap_ends[env_id] + self.gap_clearance_margin
            )

            task_success = bool(
                task_successes is not None
                and bool(task_successes[env_id].item())
            )
            success = bool(self.passed[env_id].item()) or task_success
            reason = (
                f"passed_{self.obstacle_type}"
                if success
                else self._termination_reason(env_id)
            )
            self.completed += 1
            self.successes += int(success)
            self.reason_counts[reason] += 1
            record = {
                "episode": self.completed,
                "env_id": env_id,
                "env_episode": int(self.episode_number[env_id].item()),
                "success": int(success),
                "termination_reason": reason,
                "steps": int(self.episode_steps[env_id].item()),
                "duration_s": self.episode_steps[env_id].item() * self.env.dt,
                "total_reward": self.episode_rewards[env_id].item(),
                "gap_length": self.gap_lengths[env_id].item(),
                "gap_depth": self.gap_depths[env_id].item(),
                "max_relative_x": self.max_pos_x[env_id].item(),
                "min_base_z": self.min_base_z[env_id].item(),
                "max_abs_roll": self.max_abs_roll[env_id].item(),
                "max_abs_pitch": self.max_abs_pitch[env_id].item(),
                "max_abs_dof_vel": self.max_abs_dof_vel[env_id].item(),
                "max_abs_torque": self.max_abs_torque[env_id].item(),
                "max_abs_action": self.max_abs_action[env_id].item(),
                "gap1_cleared": int(self.gap_cleared[env_id, 0].item()),
                "gap1_platform_stable": int(
                    self.gap1_platform_stable[env_id].item()
                ) if self.num_gaps >= 2 else None,
                "gap2_approached": int(self.gap2_approached[env_id].item())
                if self.num_gaps >= 2 else None,
                "gap2_cleared": int(self.gap_cleared[env_id, 1].item())
                if self.num_gaps >= 2 else None,
            }
            episode_steps = max(record["steps"], 1)
            for name in ("dof_pos", "dof_vel", "torque", "action"):
                limit_steps = int(
                    getattr(self, f"{name}_limit_steps")[env_id].item()
                )
                record[f"{name}_limit_steps"] = limit_steps
                record[f"{name}_limit_fraction"] = limit_steps / episode_steps
                record[f"{name}_limit_max_streak"] = int(
                    self._limit_max_streak[name][env_id].item()
                )
            self.episode_records.append(record)
            self._episode_writer.writerow(record)
            rate = 100.0 * self.successes / self.completed
            print(
                f"[EP {self.completed:04d}/{self.args.episodes}] "
                f"env={env_id:03d} {'SUCCESS' if success else 'FAIL':7s} "
                f"{self.obstacle_type}={record['gap_length']:.3f} m "
                f"steps={record['steps']:4d} "
                f"max_x={record['max_relative_x']:.3f} m "
                f"return={record['total_reward']:.2f} "
                f"success_rate={rate:.2f}% reason={reason}"
            )

        self._episode_file.flush()
        self.episode_number[done_ids] += 1
        self.stable_steps[done_ids] = 0
        self.passed[done_ids] = False
        self.gap_cleared[done_ids] = False
        self.gap1_platform_stable_steps[done_ids] = 0
        self.gap1_platform_stable[done_ids] = False
        self.gap2_approached[done_ids] = False
        self.episode_steps[done_ids] = 0
        self.episode_rewards[done_ids] = 0.0
        self.max_pos_x[done_ids] = -torch.inf
        self.min_base_z[done_ids] = torch.inf
        self.max_abs_roll[done_ids] = 0.0
        self.max_abs_pitch[done_ids] = 0.0
        self.max_abs_dof_vel[done_ids] = 0.0
        self.max_abs_torque[done_ids] = 0.0
        self.max_abs_action[done_ids] = 0.0
        for name in ("dof_pos", "dof_vel", "torque", "action"):
            getattr(self, f"{name}_limit_steps")[done_ids] = 0
            self._limit_current_streak[name][done_ids] = 0
            self._limit_max_streak[name][done_ids] = 0

    def step(self, actions, rewards, dones, infos, snapshot):
        self.episode_steps += 1
        self.episode_rewards += rewards
        self._update_phase_progress(snapshot)
        self.update_success(dones)
        self._write_module_audit(snapshot)
        self._write_telemetry(snapshot, actions, rewards, dones)
        self.finish_episodes(dones, infos)
        self.global_step += 1

    def update_shadow_action_equivalence(self, actions, baseline_actions):
        """Track whether the alpha-zero shadow path preserves base actions."""

        if baseline_actions is None:
            return
        difference = torch.abs(actions - baseline_actions)
        if difference.numel() > 0:
            self.shadow_action_max_abs_diff = max(
                self.shadow_action_max_abs_diff,
                float(difference.max().item()),
            )
        self.shadow_action_equivalence_exact &= bool(
            torch.equal(actions, baseline_actions)
        )

    def _gap_bin_summary(self):
        bins = defaultdict(lambda: {"episodes": 0, "successes": 0})
        width = self.args.gap_bin_width
        for record in self.episode_records:
            lower = math.floor((record["gap_length"] + 1.0e-6) / width) * width
            upper = lower + width
            key = f"[{lower:.2f}, {upper:.2f})"
            bins[key]["episodes"] += 1
            bins[key]["successes"] += record["success"]
        for stats in bins.values():
            stats["success_rate"] = (
                stats["successes"] / stats["episodes"] if stats["episodes"] else 0.0
            )
        return dict(sorted(bins.items()))

    def _phase_summary(self):
        if not self.episode_records or self.num_gaps < 2:
            return {}
        stage_names = (
            "gap1_cleared",
            "gap1_platform_stable",
            "gap2_approached",
            "gap2_cleared",
            "success",
        )
        counts = {
            name: sum(bool(record[name]) for record in self.episode_records)
            for name in stage_names
        }
        total = len(self.episode_records)
        result = {
            "episodes": total,
            "stage_counts": counts,
            "stage_rates": {
                name: counts[name] / total for name in stage_names
            },
        }
        # The stage flags are independent physical observations.  For
        # example, a robot may fly past Gap2 without satisfying the stricter
        # five-step platform-stability milestone, so marginal stage counts
        # are not guaranteed to be nested.  Conditional numerators must use
        # the intersection of both events rather than divide two marginals.
        def conditional_rate(event, condition):
            conditioned = [
                record for record in self.episode_records
                if bool(record[condition])
            ]
            if not conditioned:
                return 0.0
            return sum(
                bool(record[event]) for record in conditioned
            ) / len(conditioned)

        result["conditional_rates"] = {
            "platform_stable_given_gap1_cleared": conditional_rate(
                "gap1_platform_stable", "gap1_cleared"
            ),
            "gap2_approached_given_platform_stable": conditional_rate(
                "gap2_approached", "gap1_platform_stable"
            ),
            "gap2_cleared_given_approached": conditional_rate(
                "gap2_cleared", "gap2_approached"
            ),
            "final_success_given_gap2_cleared": conditional_rate(
                "success", "gap2_cleared"
            ),
        }
        return result

    def _joint_summary(self):
        if not self.plot_rows:
            return {}
        summary = {}
        for prefix in ("dof_pos", "dof_vel", "torque", "action"):
            values = np.asarray(
                [
                    [row[f"{prefix}_{name}"] for name in self.joint_names]
                    for row in self.plot_rows
                ],
                dtype=np.float64,
            )
            summary[prefix] = {
                "min": dict(zip(self.joint_names, values.min(axis=0).tolist())),
                "max": dict(zip(self.joint_names, values.max(axis=0).tolist())),
                "max_abs": dict(
                    zip(self.joint_names, np.abs(values).max(axis=0).tolist())
                ),
            }
        return summary

    def _joint_limit_summary(self):
        """Aggregate hard-limit exposure over every completed environment."""
        total_steps = sum(record["steps"] for record in self.episode_records)
        sustained_threshold_steps = 5  # 0.10 s at the 50 Hz control rate.
        summary = {
            "control_dt_s": float(self.env.dt),
            "sustained_threshold_steps": sustained_threshold_steps,
            "sustained_threshold_s": sustained_threshold_steps * float(self.env.dt),
            "total_episode_steps": total_steps,
        }
        for name in ("dof_pos", "dof_vel", "torque", "action"):
            step_count = sum(
                record[f"{name}_limit_steps"] for record in self.episode_records
            )
            max_streak = max(
                (record[f"{name}_limit_max_streak"] for record in self.episode_records),
                default=0,
            )
            sustained_episodes = sum(
                record[f"{name}_limit_max_streak"] >= sustained_threshold_steps
                for record in self.episode_records
            )
            summary[name] = {
                "limit_steps": step_count,
                "limit_step_fraction": step_count / total_steps if total_steps else 0.0,
                "max_consecutive_steps": max_streak,
                "max_consecutive_s": max_streak * float(self.env.dt),
                "episodes_with_sustained_limit": sustained_episodes,
                "episode_fraction_with_sustained_limit": (
                    sustained_episodes / len(self.episode_records)
                    if self.episode_records else 0.0
                ),
            }
        return summary

    def summary(self):
        rate = self.successes / self.completed if self.completed else 0.0
        lossless_shadow_gate_applicable = bool(
            self.args.belief_fusion_alpha == 0.0
            and (
                self.args.shadow_control_checkpoint is not None
                or self.args.shadow_belief_checkpoint is not None
            )
        )
        lossless_shadow_gate_passed = bool(
            lossless_shadow_gate_applicable
            and self.completed > 0
            and self.shadow_action_equivalence_exact
            and self.shadow_action_max_abs_diff == 0.0
        )
        if self.args.teacher_control:
            policy_role = "teacher_control_belief_audit"
        elif (
            self.args.shadow_control_checkpoint is not None
            or self.args.shadow_belief_checkpoint is not None
        ):
            policy_role = (
                "baseline_control_shadow_belief"
                if self.args.belief_fusion_alpha == 0.0
                else "baseline_belief_action_blend"
            )
        else:
            policy_role = (
                "student" if _is_student_task(self.args.task) else "teacher"
            )
        perlin_enabled = bool(
            self.env.cfg.terrain.BarrierTrack_kwargs.get(
                "add_perlin_noise", False
            )
        )
        ablations = {
            "dynamics_randomization_disabled": bool(
                self.args.disable_dynamics_randomization
            ),
            "friction_randomization_disabled": bool(
                self.args.disable_friction_randomization
            ),
            "mass_randomization_disabled": bool(
                self.args.disable_mass_randomization
            ),
            "com_randomization_disabled": bool(
                self.args.disable_com_randomization
            ),
            "motor_randomization_disabled": bool(
                self.args.disable_motor_randomization
            ),
            "initial_state_randomization_disabled": bool(
                self.args.disable_initial_state_randomization
            ),
            "proprio_latency_disabled": bool(self.args.disable_proprio_latency),
            "oracle_gap": bool(self.args.oracle_gap),
            "oracle_motion": bool(self.args.oracle_motion),
            "teacher_control": bool(self.args.teacher_control),
            "visual_only": bool(self.args.visual_only),
            "memory_only": bool(self.args.memory_only),
            "stale_safe": bool(self.args.stale_safe),
            "belief_shuffle": bool(self.args.belief_shuffle),
            "dynamics_shuffle": bool(self.args.dynamics_shuffle),
            "oracle_terrain_latent": bool(self.args.oracle_terrain_latent),
            # Derive this from the effective environment configuration so a
            # task whose default is a flat track is recorded truthfully even
            # when --disable_perlin was not supplied on the command line.
            "perlin_noise_disabled": not perlin_enabled,
        }
        non_perlin_ablation = any(
            value
            for name, value in ablations.items()
            if name != "perlin_noise_disabled"
        )
        return {
            "checkpoint": str(self.checkpoint),
            "shadow_control_checkpoint": self.args.shadow_control_checkpoint,
            "shadow_belief_checkpoint": self.args.shadow_belief_checkpoint,
            "belief_fusion_alpha": self.args.belief_fusion_alpha,
            "internal_belief_fusion_alpha": (
                float(self.actor_critic.belief_fusion_alpha.item())
                if hasattr(self.actor_critic, "belief_fusion_alpha")
                else None
            ),
            "dynamics_fusion_alpha": (
                float(self.actor_critic.dynamics_fusion_alpha.item())
                if hasattr(self.actor_critic, "dynamics_fusion_alpha")
                else None
            ),
            "dynamics_residual_scale": (
                float(self.actor_critic.dynamics_residual_scale.item())
                if hasattr(self.actor_critic, "dynamics_residual_scale")
                else None
            ),
            "belief_target_course_index": getattr(
                self.actor_critic, "belief_target_course_index", None
            ),
            "belief_residual_near_x_cutoff": getattr(
                self.actor_critic, "belief_residual_near_x_cutoff", None
            ),
            "gap1_phase_adapter_alpha": (
                float(self.actor_critic.gap1_phase_adapter_alpha.item())
                if hasattr(self.actor_critic, "gap1_phase_adapter_alpha")
                else None
            ),
            "gap1_phase_residual_scale": (
                float(self.actor_critic.gap1_phase_residual_scale.item())
                if hasattr(self.actor_critic, "gap1_phase_residual_scale")
                else None
            ),
            "gap1_phase_near_x_start": getattr(
                self.actor_critic, "gap1_phase_near_x_start", None
            ),
            "gap1_phase_far_x_end": getattr(
                self.actor_critic, "gap1_phase_far_x_end", None
            ),
            "gap1_phase_gate_temperature": getattr(
                self.actor_critic, "gap1_phase_gate_temperature", None
            ),
            "gap1_phase_uses_proprio_history": bool(getattr(
                self.actor_critic,
                "gap1_phase_uses_proprio_history",
                False,
            )),
            "gap1_phase_adapter_input_size": (
                int(self.actor_critic.gap1_phase_adapter.model[0].in_features)
                if hasattr(self.actor_critic, "gap1_phase_adapter") else None
            ),
            "temporal_gap_geometry_observer_enabled": bool(
                getattr(
                    self.actor_critic,
                    "use_temporal_gap_geometry_observer",
                    False,
                )
            ),
            "shadow_action_equivalence_exact": (
                self.shadow_action_equivalence_exact
                if self.args.shadow_control_checkpoint is not None
                or self.args.shadow_belief_checkpoint is not None
                else None
            ),
            "shadow_action_max_abs_diff": (
                self.shadow_action_max_abs_diff
                if self.args.shadow_control_checkpoint is not None
                or self.args.shadow_belief_checkpoint is not None
                else None
            ),
            "lossless_action_gate_applicable": (
                lossless_shadow_gate_applicable
            ),
            "lossless_action_gate_passed": lossless_shadow_gate_passed,
            "task": self.args.task,
            "policy_role": policy_role,
            "mode": (
                "play_matched"
                if self.args.match_play
                else "nominal"
                if self.args.nominal
                else "flat_randomized"
                if ablations["perlin_noise_disabled"]
                and not non_perlin_ablation
                else "ablation"
                if non_perlin_ablation
                else "randomized"
            ),
            "ablations": ablations,
            "seed": getattr(self.env.cfg, "seed", self.args.seed),
            "num_envs": self.num_envs,
            "obstacle_type": self.obstacle_type,
            "num_gaps_per_track": self.num_gaps,
            "gap_lengths_m_by_env": _to_numpy(
                self.all_gap_lengths
            ).tolist(),
            "success_target": f"stable_landing_after_final_{self.obstacle_type}",
            "requested_episodes": self.args.episodes,
            "completed_episodes": self.completed,
            "successes": self.successes,
            "failures": self.completed - self.successes,
            "success_rate": rate,
            "teacher_gate_threshold": self.args.min_teacher_success,
            "teacher_gate_passed": (
                self.completed > 0 and rate >= self.args.min_teacher_success
            ),
            # Neutral aliases used when the same evaluator is run on a student.
            "acceptance_threshold": self.args.min_teacher_success,
            "acceptance_passed": (
                self.completed > 0 and rate >= self.args.min_teacher_success
            ),
            "termination_reasons": dict(self.reason_counts),
            "gap_bins": self._gap_bin_summary(),
            "two_gap_phase_summary": self._phase_summary(),
            "success_definition": {
                "success_pos_x_m_by_env": _to_numpy(
                    self.success_pos_x
                ).tolist(),
                "landing_margin_m": self.args.landing_margin,
                "stable_steps": self.args.stable_steps,
                "min_foot_contacts": self.args.min_foot_contacts,
                "contact_force_n": self.args.contact_force,
                "base_height_range_m": [
                    self.args.min_base_height,
                    self.args.max_base_height,
                ],
                "max_abs_roll_rad": self.args.max_landing_roll,
                "max_abs_pitch_rad": self.args.max_landing_pitch,
            },
            "command_velocity_m_s": self.args.command_velocity,
            "episode_length_s": self.args.episode_length,
            "joint_names": self.joint_names,
            "joint_summary_logged_env": self._joint_summary(),
            "joint_limit_summary_all_envs": self._joint_limit_summary(),
        }

    def save_plots(self):
        if self.args.no_plots or not self.plot_rows:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[WARN] matplotlib is unavailable; skipping plots.")
            return

        times = np.asarray([row["sim_time_s"] for row in self.plot_rows])
        fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True)
        for name in self.joint_names:
            axes[0].plot(times, [r[f"dof_pos_{name}"] for r in self.plot_rows], label=name)
            axes[1].plot(times, [r[f"dof_vel_{name}"] for r in self.plot_rows])
            axes[2].plot(times, [r[f"torque_{name}"] for r in self.plot_rows])
        axes[0].set_ylabel("Joint position [rad]")
        axes[1].set_ylabel("Joint velocity [rad/s]")
        axes[2].set_ylabel("Torque [Nm]")
        axes[2].set_xlabel("Simulation time [s]")
        axes[0].legend(ncol=4, fontsize=7, loc="upper right")
        for axis in axes:
            axis.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.output_dir / "joint_states.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
        axes[0].plot(times, [r["relative_x"] for r in self.plot_rows], label="base x")
        axes[0].plot(
            times,
            [r["gap_start"] for r in self.plot_rows],
            "--",
            label=f"{self.obstacle_type} start",
        )
        axes[0].plot(
            times,
            [r["gap_end"] for r in self.plot_rows],
            "--",
            label=f"{self.obstacle_type} parameter edge",
        )
        axes[0].set_ylabel("Position [m]")
        axes[0].legend()
        axes[1].plot(times, [r["base_z"] for r in self.plot_rows], label="base z")
        axes[1].plot(times, [r["roll"] for r in self.plot_rows], label="roll")
        axes[1].plot(times, [r["pitch"] for r in self.plot_rows], label="pitch")
        axes[1].set_ylabel("Height [m] / angle [rad]")
        axes[1].set_xlabel("Simulation time [s]")
        axes[1].legend()
        for axis in axes:
            axis.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(self.output_dir / "base_states.png", dpi=160)
        plt.close(fig)

    def close(self):
        if self._telemetry_file is not None and not self._telemetry_file.closed:
            self._telemetry_file.flush()
            self._telemetry_file.close()
        if self._episode_file is not None and not self._episode_file.closed:
            self._episode_file.flush()
            self._episode_file.close()
        if (
            self._module_audit_file is not None
            and not self._module_audit_file.closed
        ):
            self._module_audit_file.flush()
            self._module_audit_file.close()

        summary = self.summary()
        with (self.output_dir / "summary.json").open("w") as file:
            json.dump(summary, file, indent=2, ensure_ascii=True)
        self.save_plots()

        print("\n" + "=" * 72)
        print("GO2 {} {} EVALUATION".format(
            self.obstacle_type.upper(), summary["policy_role"].upper()
        ))
        print("=" * 72)
        print(f"checkpoint       : {self.checkpoint}")
        print(f"mode             : {summary['mode']}")
        print(f"episodes         : {self.completed}")
        print(f"successes        : {self.successes}")
        print(f"failures         : {self.completed - self.successes}")
        print(f"success rate     : {summary['success_rate'] * 100.0:.2f}%")
        print(f"termination      : {dict(self.reason_counts)}")
        parameter_name = "gap-width" if self.obstacle_type == "leap" else "jump-depth"
        print(f"{parameter_name} bins:")
        for name, stats in summary["gap_bins"].items():
            print(
                f"  {name}: {stats['successes']}/{stats['episodes']} "
                f"({stats['success_rate'] * 100.0:.2f}%)"
            )
        gate = "PASS" if summary["acceptance_passed"] else "FAIL"
        gate_name = summary["policy_role"] + " gate"
        print(
            f"{gate_name:17s}: {gate} "
            f"(threshold {self.args.min_teacher_success * 100.0:.1f}%)"
        )
        if summary["lossless_action_gate_applicable"]:
            exact_gate = (
                "PASS" if summary["lossless_action_gate_passed"] else "FAIL"
            )
            print(
                f"{'lossless action gate':17s}: {exact_gate} "
                f"(exact={summary['shadow_action_equivalence_exact']}, "
                f"max_diff={summary['shadow_action_max_abs_diff']})"
            )
        print(f"logs             : {self.output_dir}")
        print("=" * 72)


def follow_camera(env, env_id):
    root = _to_numpy(env.root_states[env_id, :3])
    camera_position = root + np.asarray([-2.6, -2.2, 1.2])
    camera_target = root + np.asarray([1.0, 0.0, 0.15])
    env.set_camera(camera_position, camera_target)


@torch.no_grad()
def play(args):
    if not 0.0 <= args.belief_fusion_alpha <= 1.0:
        raise ValueError("--belief_fusion_alpha must be in [0, 1]")
    if (
        args.internal_belief_fusion_alpha is not None
        and not 0.0 <= args.internal_belief_fusion_alpha <= 1.0
    ):
        raise ValueError(
            "--internal_belief_fusion_alpha must be in [0, 1]"
        )
    if (
        args.gap1_phase_adapter_alpha is not None
        and not 0.0 <= args.gap1_phase_adapter_alpha <= 1.0
    ):
        raise ValueError(
            "--gap1_phase_adapter_alpha must be in [0, 1]"
        )
    if (
        args.gap1_phase_residual_scale is not None
        and not 0.0 <= args.gap1_phase_residual_scale <= 1.0
    ):
        raise ValueError(
            "--gap1_phase_residual_scale must be in [0, 1]"
        )
    if (
        args.dynamics_fusion_alpha is not None
        and not 0.0 <= args.dynamics_fusion_alpha <= 1.0
    ):
        raise ValueError("--dynamics_fusion_alpha must be in [0, 1]")
    if (
        args.dynamics_residual_scale is not None
        and not 0.0 <= args.dynamics_residual_scale <= 1.0
    ):
        raise ValueError("--dynamics_residual_scale must be in [0, 1]")
    shadow_checkpoint_count = sum((
        args.shadow_control_checkpoint is not None,
        args.shadow_belief_checkpoint is not None,
    ))
    if shadow_checkpoint_count > 1:
        raise ValueError(
            "Use only one of --shadow_control_checkpoint and "
            "--shadow_belief_checkpoint"
        )
    if args.belief_fusion_alpha != 0.0 and shadow_checkpoint_count == 0:
        raise ValueError(
            "--belief_fusion_alpha requires a shadow checkpoint"
        )
    if args.teacher_control and shadow_checkpoint_count:
        raise ValueError(
            "--teacher_control and shadow checkpoints are mutually "
            "exclusive"
        )

    checkpoint, checkpoint_number = resolve_checkpoint(args.checkpoint_path)
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    configure_evaluation(env_cfg, args)
    if hasattr(train_cfg.policy, "max_course_gaps"):
        # Detector/checkpoint tensor shapes stay at max_gap_slots, while the
        # monotonic identity lifecycle follows the evaluated course length.
        train_cfg.policy.max_course_gaps = min(
            int(args.num_gaps), int(train_cfg.policy.max_gap_slots)
        )
    if args.visual_height_frame_age is not None:
        if args.visual_height_frame_age <= 0.0:
            raise ValueError("--visual_height_frame_age must be positive")
        train_cfg.policy.visual_height_frame_age = (
            args.visual_height_frame_age
        )
    if args.visual_gap_frame_age is not None:
        if args.visual_gap_frame_age < 0.0:
            raise ValueError("--visual_gap_frame_age must be non-negative")
        train_cfg.policy.visual_gap_frame_age = args.visual_gap_frame_age
    if args.freeze_matched_gap_translation:
        train_cfg.policy.correct_matched_gap_translation = False
    if args.regular_gap_prior and hasattr(
        train_cfg.policy, "use_regular_gap_prior"
    ):
        train_cfg.policy.use_regular_gap_prior = True
    if args.enable_temporal_gap_geometry_observer:
        if not hasattr(train_cfg.policy, "use_temporal_gap_geometry_observer"):
            raise ValueError(
                "This policy does not implement a temporal Gap geometry observer"
            )
        train_cfg.policy.use_temporal_gap_geometry_observer = True
    if args.temporal_gap_confidence_threshold is not None:
        if not 0.0 < args.temporal_gap_confidence_threshold < 1.0:
            raise ValueError(
                "--temporal_gap_confidence_threshold must be in (0, 1)"
            )
        if not hasattr(train_cfg.policy, "temporal_gap_confidence_threshold"):
            raise ValueError(
                "This policy does not implement temporal Gap confidence gating"
            )
        train_cfg.policy.temporal_gap_confidence_threshold = (
            args.temporal_gap_confidence_threshold
        )
    if args.belief_target_course_index is not None:
        max_course_gaps = int(getattr(
            train_cfg.policy,
            "max_course_gaps",
            getattr(train_cfg.policy, "max_gap_slots", 1),
        ))
        if not 0 <= args.belief_target_course_index < max_course_gaps:
            raise ValueError(
                "--belief_target_course_index must be in [0, {})".format(
                    max_course_gaps
                )
            )
        train_cfg.policy.belief_target_course_index = int(
            args.belief_target_course_index
        )
    if args.belief_residual_near_x_cutoff is not None:
        if args.belief_residual_near_x_cutoff <= 0.0:
            raise ValueError(
                "--belief_residual_near_x_cutoff must be positive"
            )
        train_cfg.policy.belief_residual_near_x_cutoff = float(
            args.belief_residual_near_x_cutoff
        )
    for option_name in (
        "gap1_phase_near_x_start",
        "gap1_phase_far_x_end",
        "gap1_phase_gate_temperature",
    ):
        option_value = getattr(args, option_name)
        if option_value is not None:
            if not hasattr(train_cfg.policy, option_name):
                raise ValueError(
                    f"--{option_name} requires a Gap1 phase adapter policy"
                )
            setattr(train_cfg.policy, option_name, float(option_value))
    if hasattr(train_cfg.policy, "gap1_phase_gate_temperature") and (
        float(train_cfg.policy.gap1_phase_gate_temperature) <= 0.0
        or float(train_cfg.policy.gap1_phase_near_x_start)
        <= float(train_cfg.policy.gap1_phase_far_x_end)
    ):
        raise ValueError(
            "Gap1 phase window requires a positive temperature and "
            "near-x start greater than far-x end"
        )
    if args.visual_height_near_dilation_rows is not None:
        train_cfg.policy.visual_height_near_dilation_rows = (
            args.visual_height_near_dilation_rows
        )
    if args.visual_height_confidence_threshold is not None:
        if not 0.0 < args.visual_height_confidence_threshold < 1.0:
            raise ValueError(
                "--visual_height_confidence_threshold must be in (0, 1)"
            )
        train_cfg.policy.visual_height_confidence_threshold = (
            args.visual_height_confidence_threshold
        )
    if args.visual_gap_interval_near_offset is not None:
        train_cfg.policy.visual_gap_interval_near_offset = (
            args.visual_gap_interval_near_offset
        )
    if args.visual_gap_interval_width_offset is not None:
        train_cfg.policy.visual_gap_interval_width_offset = (
            args.visual_gap_interval_width_offset
        )
    if args.learned_motion:
        train_cfg.policy.use_kinematic_ego_motion = False
        train_cfg.policy.use_command_ego_motion = False
    elif args.kinematic_motion:
        # Deployment-safe propagation from the policy's proprioceptive state
        # estimator. This is distinct from both simulator oracle motion and
        # the auxiliary six-DoF motion head selected by --learned_motion.
        train_cfg.policy.use_kinematic_ego_motion = True
        train_cfg.policy.use_command_ego_motion = False

    # Build the runner without its CUDA-only torch.load path, then load only
    # the policy weights with an explicit device mapping below.
    train_cfg.runner.resume = False
    train_cfg.runner.load_run = str(checkpoint.parent)
    train_cfg.runner.checkpoint = checkpoint_number
    train_cfg.runner_class_name = "OnPolicyRunner"
    args.load_run = None
    args.checkpoint = None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir is None:
        evaluation_dir = (
            "student_evaluation" if _is_student_task(args.task)
            else "teacher_evaluation"
        )
        output_dir = checkpoint.parent / evaluation_dir / timestamp
    else:
        output_dir = Path(args.output_dir).expanduser().resolve()

    print(f"[INFO] task       : {args.task}")
    print(f"[INFO] checkpoint : {checkpoint}")
    print(f"[INFO] output     : {output_dir}")
    perlin_enabled = bool(
        env_cfg.terrain.BarrierTrack_kwargs.get("add_perlin_noise", False)
    )
    has_non_perlin_ablation = any((
        args.disable_dynamics_randomization,
        args.disable_friction_randomization,
        args.disable_mass_randomization,
        args.disable_com_randomization,
        args.disable_motor_randomization,
        args.disable_initial_state_randomization,
        args.disable_proprio_latency,
    ))
    mode = (
        "play_matched"
        if args.match_play
        else "nominal"
        if args.nominal
        else "flat_randomized"
        if not perlin_enabled and not has_non_perlin_ablation
        else "ablation"
        if has_non_perlin_ablation
        else "randomized"
    )
    print(f"[INFO] mode       : {mode}")

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    if (args.belief_shuffle or args.dynamics_shuffle) and env.num_envs < 2:
        raise ValueError(
            "belief/dynamics shuffle requires at least two parallel environments"
        )
    obs, privileged_obs = env.reset()
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg,
        log_root=None,
        save_cfg=False,
    )
    actor_critic = runner.alg.actor_critic
    loaded_checkpoint = torch.load(checkpoint, map_location=env.device)
    actor_critic.load_state_dict(loaded_checkpoint["model_state_dict"], strict=True)
    if args.internal_belief_fusion_alpha is not None:
        if not hasattr(actor_critic, "set_belief_fusion_alpha"):
            raise ValueError(
                "--internal_belief_fusion_alpha requires a residual-belief policy"
            )
        actor_critic.set_belief_fusion_alpha(
            args.internal_belief_fusion_alpha
        )
    if args.gap1_phase_adapter_alpha is not None:
        if not hasattr(actor_critic, "set_gap1_phase_adapter_alpha"):
            raise ValueError(
                "--gap1_phase_adapter_alpha requires a Gap1 phase adapter"
            )
        actor_critic.set_gap1_phase_adapter_alpha(
            args.gap1_phase_adapter_alpha
        )
    if args.gap1_phase_residual_scale is not None:
        if not hasattr(actor_critic, "set_gap1_phase_residual_scale"):
            raise ValueError(
                "--gap1_phase_residual_scale requires a Gap1 phase adapter"
            )
        actor_critic.set_gap1_phase_residual_scale(
            args.gap1_phase_residual_scale
        )
    if args.dynamics_fusion_alpha is not None:
        if not hasattr(actor_critic, "set_dynamics_fusion_alpha"):
            raise ValueError(
                "--dynamics_fusion_alpha requires a dynamics-belief policy"
            )
        actor_critic.set_dynamics_fusion_alpha(
            args.dynamics_fusion_alpha
        )
    if args.dynamics_residual_scale is not None:
        if not hasattr(actor_critic, "set_dynamics_residual_scale"):
            raise ValueError(
                "--dynamics_residual_scale requires a dynamics-belief policy"
            )
        actor_critic.set_dynamics_residual_scale(
            args.dynamics_residual_scale
        )
    runner.current_learning_iteration = loaded_checkpoint.get(
        "iter", checkpoint_number
    )
    print(
        f"[INFO] loaded checkpoint iteration "
        f"{runner.current_learning_iteration} on {env.device}"
    )

    # Stage-1 lossless integration: the MultiGap policy above advances and
    # audits Deployable Gap Belief v1, while an independently loaded,
    # non-oracle depth student supplies the control action. Keeping the two
    # recurrent policies separate preserves both checkpoints' encoder and
    # estimator feature distributions. At alpha=0 the action tensor is
    # selected directly from the base policy (not numerically reconstructed),
    # which makes exact action equivalence an enforceable invariant.
    shadow_control_actor = None
    shadow_control_checkpoint = None
    if args.shadow_control_checkpoint is not None:
        shadow_control_checkpoint, shadow_control_iteration = resolve_checkpoint(
            args.shadow_control_checkpoint
        )
        _, shadow_train_cfg = task_registry.get_cfgs(
            name="go2_leap_distill_v1"
        )
        shadow_policy_cfg = class_to_dict(shadow_train_cfg.policy)
        with _preserve_global_rng_state():
            shadow_control_actor = build_actor_critic(
                env,
                shadow_train_cfg.runner.policy_class_name,
                shadow_policy_cfg,
            ).to(env.device)
            shadow_checkpoint_data = torch.load(
                shadow_control_checkpoint, map_location=env.device
            )
            shadow_control_actor.load_state_dict(
                shadow_checkpoint_data["model_state_dict"], strict=True
            )
        shadow_control_actor.eval()
        print(
            "[SHADOW] control checkpoint: {} (iteration {})".format(
                shadow_control_checkpoint,
                shadow_checkpoint_data.get("iter", shadow_control_iteration),
            )
        )
        print(
            (
                "[SHADOW] single-checkpoint TTBE action-equivalence audit; "
                if hasattr(actor_critic, "set_belief_fusion_alpha")
                else "[SHADOW] Deployable Gap Belief v1 runs旁路; "
            )
            + "action fusion alpha={:.3f}".format(
                args.belief_fusion_alpha
            )
        )

    shadow_belief_actor = None
    shadow_belief_checkpoint = None
    if args.shadow_belief_checkpoint is not None:
        if hasattr(actor_critic, "get_auxiliary_predictions"):
            raise ValueError(
                "--shadow_belief_checkpoint expects a non-MultiGap base "
                "checkpoint as --checkpoint_path"
            )
        shadow_belief_checkpoint, shadow_belief_iteration = resolve_checkpoint(
            args.shadow_belief_checkpoint
        )
        _, shadow_belief_cfg = task_registry.get_cfgs(
            name=args.shadow_belief_task
        )
        shadow_belief_cfg.policy.max_course_gaps = min(
            int(args.num_gaps),
            int(shadow_belief_cfg.policy.max_gap_slots),
        )
        if args.regular_gap_prior:
            shadow_belief_cfg.policy.use_regular_gap_prior = True
        if args.visual_gap_frame_age is not None:
            shadow_belief_cfg.policy.visual_gap_frame_age = (
                args.visual_gap_frame_age
            )
        if args.visual_height_frame_age is not None:
            shadow_belief_cfg.policy.visual_height_frame_age = (
                args.visual_height_frame_age
            )
        if args.learned_motion:
            shadow_belief_cfg.policy.use_kinematic_ego_motion = False
            shadow_belief_cfg.policy.use_command_ego_motion = False
        elif args.kinematic_motion:
            shadow_belief_cfg.policy.use_kinematic_ego_motion = True
            shadow_belief_cfg.policy.use_command_ego_motion = False
        shadow_belief_policy_cfg = class_to_dict(shadow_belief_cfg.policy)
        with _preserve_global_rng_state():
            shadow_belief_actor = build_actor_critic(
                env,
                shadow_belief_cfg.runner.policy_class_name,
                shadow_belief_policy_cfg,
            ).to(env.device)
            shadow_belief_data = torch.load(
                shadow_belief_checkpoint, map_location=env.device
            )
            shadow_belief_actor.load_state_dict(
                shadow_belief_data["model_state_dict"], strict=True
            )
        shadow_belief_actor.eval()
        print(
            "[SHADOW] belief checkpoint: {} (iteration {})".format(
                shadow_belief_checkpoint,
                shadow_belief_data.get("iter", shadow_belief_iteration),
            )
        )
        print(
            "[SHADOW] model_25000 remains the base controller; "
            "action fusion alpha={:.3f}".format(args.belief_fusion_alpha)
        )

    belief_actor_critic = (
        shadow_belief_actor
        if shadow_belief_actor is not None
        else actor_critic
    )

    module_audit_options = {
        "oracle_gap": args.oracle_gap,
        "oracle_motion": args.oracle_motion,
        "oracle_base_height": args.oracle_base_height,
        "visual_only": args.visual_only,
        "memory_only": args.memory_only,
        "stale_safe": args.stale_safe,
        "belief_shuffle": args.belief_shuffle,
        "dynamics_shuffle": args.dynamics_shuffle,
        "oracle_terrain_latent": args.oracle_terrain_latent,
    }
    module_audit_enabled = any(module_audit_options.values())
    if module_audit_enabled:
        if not hasattr(belief_actor_critic, "configure_module_audit"):
            raise ValueError(
                "Module-audit flags require a MultiGapStudentPolicy checkpoint"
            )
        if not hasattr(env, "get_auxiliary_supervision"):
            raise ValueError(
                "Module-audit flags require an environment with auxiliary supervision"
            )
        belief_actor_critic.configure_module_audit(**module_audit_options)
        enabled_names = [
            name for name, enabled in module_audit_options.items() if enabled
        ]
        print(f"[AUDIT] enabled: {', '.join(enabled_names)}")

    if args.oracle_lin_vel:
        if not hasattr(actor_critic, "replace_state_prob"):
            raise ValueError("--oracle_lin_vel requires a state-estimator policy")
        # The raw student observation already contains simulator linear
        # velocity as the supervised estimator target. A zero replacement
        # probability exposes it to the actor for this diagnostic only.
        actor_critic.replace_state_prob = 0.0
        print("[ABLATION] actor uses simulator ground-truth linear velocity")

    oracle_latent_encoder = None
    teacher_actor_critic = getattr(runner.alg, "teacher_actor_critic", None)
    if args.teacher_control:
        if teacher_actor_critic is None:
            raise ValueError(
                "--teacher_control requires a runner with a teacher policy"
            )
        teacher_actor_critic.eval()
        print(
            "[AUDIT] teacher controls joints; student belief remains non-oracle"
        )
    if args.oracle_height_latent:
        if teacher_actor_critic is None:
            raise ValueError(
                "--oracle_height_latent requires an algorithm with a teacher policy"
            )
        if not hasattr(actor_critic, "encoders") or len(actor_critic.encoders) != 1:
            raise ValueError(
                "--oracle_height_latent currently requires one student encoder"
            )
        # Keep the concrete Conv2dHeadModel instance because the encoder
        # mixer dispatches by module type. Replace only its forward result.
        oracle_latent_encoder = actor_critic.encoders[0]
        oracle_latent_encoder.cached_oracle_latent = None

        def oracle_forward(module, observations):
            latent = module.cached_oracle_latent
            if latent is None:
                raise RuntimeError(
                    "Oracle height latent was not populated for this step"
                )
            if latent.shape[0] != observations.shape[0]:
                raise RuntimeError(
                    "Oracle height latent batch does not match observation batch"
                )
            return latent

        oracle_latent_encoder.forward = types.MethodType(
            oracle_forward,
            oracle_latent_encoder,
        )
        teacher_actor_critic.eval()
        print("[ABLATION] depth CNN replaced by teacher height-measurement latent")

    policy = runner.get_inference_policy(device=env.device)
    evaluator = TeacherEvaluator(
        env=env,
        actor_critic=belief_actor_critic,
        args=args,
        checkpoint=checkpoint,
        output_dir=output_dir,
    )

    obstacle_parameters = _to_numpy(evaluator.all_gap_lengths)
    print(
        f"[INFO] {evaluator.obstacle_type}s/track: "
        f"{evaluator.num_gaps}"
    )
    parameter_name = "width" if evaluator.obstacle_type == "leap" else "depth"
    for obstacle_index in range(evaluator.num_gaps):
        values = obstacle_parameters[:, obstacle_index]
        print(
            f"[INFO] {evaluator.obstacle_type} {obstacle_index + 1:02d} "
            f"{parameter_name}: min={values.min():.3f} m, "
            f"max={values.max():.3f} m, mean={values.mean():.3f} m"
        )
    print(f"[INFO] joints      : {', '.join(env.dof_names)}")

    try:
        while evaluator.completed < args.episodes:
            auxiliary_supervision = (
                env.get_auxiliary_supervision()
                if hasattr(env, "get_auxiliary_supervision")
                else None
            )
            if module_audit_enabled:
                if teacher_actor_critic is None:
                    raise RuntimeError(
                        "Module audit requires a teacher policy for terrain labels"
                    )
                height_slice = teacher_actor_critic.encoder_obs_slices[0][0]
                auxiliary_supervision["height_measurements_gt"] = (
                    privileged_obs[..., height_slice]
                )
                auxiliary_supervision["terrain_latent_gt"] = (
                    teacher_actor_critic.get_encoder_latent(
                        privileged_obs,
                        "height_measurements",
                    )
                )
            if module_audit_enabled:
                belief_actor_critic.set_module_audit_supervision(
                    auxiliary_supervision
                )
            if oracle_latent_encoder is not None:
                oracle_latent_encoder.cached_oracle_latent = (
                    teacher_actor_critic.get_encoder_latent(
                        privileged_obs,
                        "height_measurements",
                    )
                )
            if shadow_control_actor is not None:
                # The primary MultiGap forward is diagnostic in this mode.
                # Its estimator currently samples a replacement mask even in
                # inference, so isolate that RNG consumption from the base
                # controller and environment reset stream.
                with _preserve_global_rng_state():
                    primary_actions = policy(obs.detach())
            else:
                primary_actions = policy(obs.detach())
            baseline_actions = None
            if shadow_belief_actor is not None:
                baseline_actions = primary_actions
                with _preserve_global_rng_state():
                    belief_actions = shadow_belief_actor.act_inference(
                        obs.detach()
                    )
                if args.belief_fusion_alpha == 0.0:
                    actions = baseline_actions
                elif args.belief_fusion_alpha == 1.0:
                    actions = belief_actions
                else:
                    actions = torch.lerp(
                        baseline_actions,
                        belief_actions,
                        args.belief_fusion_alpha,
                    )
            elif shadow_control_actor is not None:
                baseline_actions = shadow_control_actor.act_inference(
                    obs.detach()
                )
                if args.belief_fusion_alpha == 0.0:
                    actions = baseline_actions
                elif args.belief_fusion_alpha == 1.0:
                    actions = primary_actions
                else:
                    actions = torch.lerp(
                        baseline_actions,
                        primary_actions,
                        args.belief_fusion_alpha,
                    )
            else:
                actions = (
                    teacher_actor_critic.act_inference(privileged_obs.detach())
                    if args.teacher_control
                    else primary_actions
                )
            evaluator.update_shadow_action_equivalence(
                actions, baseline_actions
            )
            snapshot = evaluator._state_snapshot(
                actions, auxiliary_supervision=auxiliary_supervision
            )
            obs, privileged_obs, rewards, dones, infos = env.step(actions.detach())
            dones_bool = dones.to(torch.bool)
            evaluator.step(
                actions=actions,
                rewards=rewards,
                dones=dones_bool,
                infos=infos,
                snapshot=snapshot,
            )
            actor_critic.reset(dones_bool)
            if shadow_belief_actor is not None:
                shadow_belief_actor.reset(dones_bool)
            if shadow_control_actor is not None:
                shadow_control_actor.reset(dones_bool)
            if args.teacher_control:
                teacher_actor_critic.reset(dones_bool)

            if not args.headless and not args.no_camera_follow:
                follow_camera(env, args.log_env_id)
            if args.slow > 0.0:
                time.sleep(args.slow)
    except (KeyboardInterrupt, SystemExit):
        print("\n[INFO] Evaluation interrupted; saving completed results.")
    finally:
        evaluator.close()


if __name__ == "__main__":
    args = get_args(
        [
            {
                "name": "--checkpoint_path",
                "type": str,
                "default": DEFAULT_CHECKPOINT,
                "help": "Absolute or relative path to the teacher checkpoint.",
            },
            {
                "name": "--episodes",
                "type": int,
                "default": 20,
                "help": "Number of completed episodes to evaluate.",
            },
            {
                "name": "--episode_length",
                "type": float,
                "default": 8.0,
                "help": "Maximum episode duration in seconds.",
            },
            {
                "name": "--command_velocity",
                "type": float,
                "default": 1.65,
                "help": "Fixed forward velocity command in m/s.",
            },
            {
                "name": "--nominal",
                "action": "store_true",
                "default": False,
                "help": "Disable domain randomization, Perlin noise and proprioceptive latency.",
            },
            {
                "name": "--match_play",
                "action": "store_true",
                "default": False,
                "help": (
                    "Match the jump teacher playback/clean-BC initial position "
                    "and control dynamics."
                ),
            },
            {
                "name": "--oracle_lin_vel",
                "action": "store_true",
                "default": False,
                "help": (
                    "Diagnostic only: expose simulator linear velocity to "
                    "the actor instead of the learned estimator output."
                ),
            },
            {
                "name": "--oracle_height_latent",
                "action": "store_true",
                "default": False,
                "help": (
                    "Diagnostic only: replace the student depth-CNN latent "
                    "with the teacher height-measurement latent."
                ),
            },
            {
                "name": "--oracle_gap",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: write exact future Gap geometry on real new "
                    "camera frames and propagate it between frames."
                ),
            },
            {
                "name": "--oracle_motion",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: propagate terrain memory with simulator "
                    "ground-truth pose increments."
                ),
            },
            {
                "name": "--oracle_base_height",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: construct the analytic teacher height "
                    "raster with simulator ground-truth base height."
                ),
            },
            {
                "name": "--learned_motion",
                "action": "store_true",
                "default": False,
                "help": (
                    "Use the learned ego-motion head instead of deterministic "
                    "velocity integration for temporal Gap propagation."
                ),
            },
            {
                "name": "--kinematic_motion",
                "action": "store_true",
                "default": False,
                "help": (
                    "Propagate terrain memory with the policy's non-oracle "
                    "proprioceptive state-estimator velocity."
                ),
            },
            {
                "name": "--visual_height_frame_age",
                "type": float,
                "default": None,
                "help": (
                    "Audit override for capture-to-control alignment of the "
                    "visual height raster, in seconds."
                ),
            },
            {
                "name": "--visual_gap_frame_age",
                "type": float,
                "default": None,
                "help": (
                    "Override capture-to-control alignment age for visual "
                    "Gap intervals."
                ),
            },
            {
                "name": "--freeze_matched_gap_translation",
                "action": "store_true",
                "default": False,
                "help": (
                    "Do not re-anchor an existing Gap identity from later "
                    "visual frames; propagate its first reliable geometry."
                ),
            },
            {
                "name": "--regular_gap_prior",
                "action": "store_true",
                "default": False,
                "help": (
                    "Complete occluded downstream gaps using the configured "
                    "fixed inter-gap platform spacing."
                ),
            },
            {
                "name": "--visual_height_near_dilation_rows",
                "type": int,
                "default": None,
                "help": (
                    "Audit correction for systematic near-edge under-width; "
                    "extend each connected detection toward the robot."
                ),
            },
            {
                "name": "--visual_height_confidence_threshold",
                "type": float,
                "default": None,
                "help": "Audit override for row-detector confidence cutoff.",
            },
            {
                "name": "--visual_only",
                "action": "store_true",
                "default": False,
                "help": "Module audit: force every fusion gate to visual (1).",
            },
            {
                "name": "--memory_only",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: write visual memory once per real camera "
                    "frame and only propagate it on repeated-frame steps."
                ),
            },
            {
                "name": "--visual_gap_interval_near_offset",
                "type": float,
                "default": None,
                "help": (
                    "Audit-only metric offset added to every decoded visual "
                    "Gap near/far edge before temporal fusion."
                ),
            },
            {
                "name": "--visual_gap_interval_width_offset",
                "type": float,
                "default": None,
                "help": (
                    "Audit-only metric offset added to decoded visual Gap "
                    "width and far edge."
                ),
            },
            {
                "name": "--stale_safe",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: force the fusion gate to memory (0) when "
                    "the simulator reports a repeated depth frame."
                ),
            },
            {
                "name": "--oracle_terrain_latent",
                "action": "store_true",
                "default": False,
                "help": (
                    "Module audit: bypass the complete visual/memory/fusion "
                    "terrain path and feed the teacher height encoder latent "
                    "directly to the actor GRU."
                ),
            },
            {
                "name": "--belief_shuffle",
                "action": "store_true",
                "default": False,
                "help": (
                    "Causal ablation: cyclically mismatch each environment's "
                    "TTBE belief with another environment before the residual "
                    "adapter. Requires at least two parallel environments."
                ),
            },
            {
                "name": "--dynamics_shuffle",
                "action": "store_true",
                "default": False,
                "help": (
                    "Causal ablation: cyclically mismatch the inferred "
                    "robot-dynamics belief across parallel environments."
                ),
            },
            {
                "name": "--disable_dynamics_randomization",
                "action": "store_true",
                "default": False,
                "help": "Ablation: disable friction, mass, COM and motor randomization.",
            },
            *[
                {
                    "name": "--disable_{}_randomization".format(axis),
                    "action": "store_true",
                    "default": False,
                    "help": "Ablation: disable only {} randomization.".format(label),
                }
                for axis, label in (
                    ("friction", "friction"),
                    ("mass", "base-mass"),
                    ("com", "center-of-mass"),
                    ("motor", "motor-strength"),
                )
            ],
            {
                "name": "--disable_initial_state_randomization",
                "action": "store_true",
                "default": False,
                "help": "Ablation: use the nominal reset pose and velocity.",
            },
            {
                "name": "--disable_proprio_latency",
                "action": "store_true",
                "default": False,
                "help": "Ablation: remove proprioceptive sensor latency.",
            },
            {
                "name": "--disable_camera_latency",
                "action": "store_true",
                "default": False,
                "help": (
                    "Ablation: remove forward-camera latency and refresh the "
                    "depth observation every policy step."
                ),
            },
            {
                "name": "--fixed_camera_pose",
                "action": "store_true",
                "default": False,
                "help": (
                    "Ablation: use the configured camera-position, rotation "
                    "and FOV center values without mount randomization."
                ),
            },
            {
                "name": "--disable_perlin",
                "action": "store_true",
                "default": False,
                "help": "Ablation: disable BarrierTrack Perlin noise.",
            },
            {
                "name": "--show_depth",
                "action": "store_true",
                "default": False,
                "help": (
                    "For a one-environment GUI run, display the camera "
                    "pose axes and the processed 48x64 depth observation "
                    "consumed by the student."
                ),
            },
            {
                "name": "--num_gaps",
                "type": int,
                "default": None,
                "help": (
                    "Number of consecutive leap or jump obstacles generated "
                    "in each BarrierTrack course. Compact teacher tasks use "
                    "their trained count when omitted; an explicit different "
                    "count is a generalization audit. Success means stable "
                    "landing after the final obstacle."
                ),
            },
            {
                "name": "--gap_spacing",
                "type": float,
                "default": None,
                "help": (
                    "Optional far-edge to next near-edge spacing for leap "
                    "courses. The default keeps the task configuration."
                ),
            },
            {
                "name": "--compact_gap_layout",
                "action": "store_true",
                "default": False,
                "help": (
                    "Evaluation-only layout for visualizing two or more "
                    "fixed-width compact leap Gaps. Repack each terrain block "
                    "to fixed_gap_width + gap_spacing; requires "
                    "--fixed_gap_width and --gap_spacing."
                ),
            },
            {
                "name": "--fixed_gap_width",
                "type": float,
                "default": None,
                "help": (
                    "Optional fixed leap width, primarily for compact-spacing "
                    "curriculum audits that must fit BarrierTrack blocks."
                ),
            },
            {
                "name": "--min_gap_width",
                "type": float,
                "default": None,
                "help": (
                    "Minimum randomized leap width. Supply together with "
                    "--max_gap_width; final two-Gap acceptance uses 0.3."
                ),
            },
            {
                "name": "--max_gap_width",
                "type": float,
                "default": None,
                "help": (
                    "Maximum randomized leap width. Supply together with "
                    "--min_gap_width; final two-Gap acceptance uses 0.5."
                ),
            },
            {
                "name": "--landing_margin",
                "type": float,
                "default": 0.50,
                "help": (
                    "Required forward distance after a leap gap; jump uses "
                    "termination.success_pos_x instead."
                ),
            },
            {
                "name": "--success_pos_x",
                "type": float,
                "default": None,
                "help": (
                    "Jump success position relative to the track origin. "
                    "Defaults to task termination.success_pos_x, then to one "
                    "metre after the jump block starts."
                ),
            },
            {
                "name": "--stable_steps",
                "type": int,
                "default": 5,
                "help": "Consecutive stable landing steps required for success.",
            },
            {
                "name": "--min_foot_contacts",
                "type": int,
                "default": 1,
                "help": "Minimum contacting feet during stable landing.",
            },
            {
                "name": "--contact_force",
                "type": float,
                "default": 1.0,
                "help": "Vertical foot contact-force threshold in newtons.",
            },
            {
                "name": "--min_base_height",
                "type": float,
                "default": 0.15,
                "help": "Minimum stable base height relative to the track origin.",
            },
            {
                "name": "--max_base_height",
                "type": float,
                "default": 0.80,
                "help": "Maximum stable base height relative to the track origin.",
            },
            {
                "name": "--max_landing_roll",
                "type": float,
                "default": 0.60,
                "help": "Maximum absolute landing roll angle in radians.",
            },
            {
                "name": "--max_landing_pitch",
                "type": float,
                "default": 0.70,
                "help": "Maximum absolute landing pitch angle in radians.",
            },
            {
                "name": "--gap_bin_width",
                "type": float,
                "default": 0.10,
                "help": "Gap-width bin size used by summary statistics.",
            },
            {
                "name": "--min_teacher_success",
                "type": float,
                "default": 0.80,
                "help": "Minimum success rate for the printed teacher gate.",
            },
            {
                "name": "--log_env_id",
                "type": int,
                "default": 0,
                "help": "Environment whose step-level proprioception is logged.",
            },
            {
                "name": "--module_audit_all_envs",
                "action": "store_true",
                "default": False,
                "help": (
                    "Write module_audit.csv rows for every parallel environment "
                    "instead of only --log_env_id."
                ),
            },
            {
                "name": "--teacher_control",
                "action": "store_true",
                "default": False,
                "help": (
                    "Belief-module audit only: run the non-oracle student "
                    "forward pass but let the privileged teacher control joints."
                ),
            },
            {
                "name": "--shadow_control_checkpoint",
                "type": str,
                "default": None,
                "help": (
                    "Run the loaded MultiGap policy as a shadow belief module "
                    "while this non-oracle go2_leap_distill_v1 checkpoint "
                    "supplies the control action. Intended for lossless "
                    "model_25000 stage-1 integration."
                ),
            },
            {
                "name": "--shadow_belief_checkpoint",
                "type": str,
                "default": None,
                "help": (
                    "Keep --checkpoint_path as the lossless base controller "
                    "and run this MultiGap checkpoint only as Deployable Gap "
                    "Belief v1. This is the recommended model_25000 stage-1 "
                    "mode."
                ),
            },
            {
                "name": "--shadow_belief_task",
                "type": str,
                "default": "go2_compact_multi_gap_ttbe_v1",
                "help": (
                    "Registered task whose policy/config is used to construct "
                    "--shadow_belief_checkpoint."
                ),
            },
            {
                "name": "--belief_fusion_alpha",
                "type": float,
                "default": 0.0,
                "help": (
                    "Action-space diagnostic blend between the shadow base "
                    "controller (0) and MultiGap student (1). Stage-1 hard "
                    "acceptance requires exactly 0."
                ),
            },
            {
                "name": "--internal_belief_fusion_alpha",
                "type": float,
                "default": None,
                "help": (
                    "Override the loaded policy's internal latent belief-residual "
                    "alpha. This is separate from --belief_fusion_alpha, which "
                    "only blends two shadow policies."
                ),
            },
            {
                "name": "--dynamics_fusion_alpha",
                "type": float,
                "default": None,
                "help": (
                    "Override the loaded policy's internal proprioceptive "
                    "dynamics-belief fusion alpha."
                ),
            },
            {
                "name": "--dynamics_residual_scale",
                "type": float,
                "default": None,
                "help": (
                    "Override the loaded policy's bounded dynamics residual "
                    "scale."
                ),
            },
            {
                "name": "--belief_target_course_index",
                "type": int,
                "default": None,
                "help": (
                    "Override the internal belief residual course slot for a "
                    "controlled Gap1/Gap2 causal evaluation."
                ),
            },
            {
                "name": "--belief_residual_near_x_cutoff",
                "type": float,
                "default": None,
                "help": (
                    "Override the near-edge distance where the internal "
                    "belief residual starts fading before takeoff."
                ),
            },
            {
                "name": "--gap1_phase_adapter_alpha",
                "type": float,
                "default": None,
                "help": (
                    "Override the loaded Gap1 phase adapter alpha for a "
                    "controlled ablation."
                ),
            },
            {
                "name": "--gap1_phase_residual_scale",
                "type": float,
                "default": None,
                "help": (
                    "Override the independent Gap1 latent-residual scale."
                ),
            },
            {
                "name": "--gap1_phase_near_x_start",
                "type": float,
                "default": None,
                "help": "Override the believed Gap1 near-edge gate start.",
            },
            {
                "name": "--gap1_phase_far_x_end",
                "type": float,
                "default": None,
                "help": "Override the believed Gap1 far-edge gate end.",
            },
            {
                "name": "--gap1_phase_gate_temperature",
                "type": float,
                "default": None,
                "help": "Override the Gap1 phase gate temperature.",
            },
            {
                "name": "--enable_temporal_gap_geometry_observer",
                "action": "store_true",
                "default": False,
                "help": (
                    "Enable the checkpoint's depth-history + proprio-history "
                    "Gap geometry observer for a direct P3 residual-control run."
                ),
            },
            {
                "name": "--temporal_gap_confidence_threshold",
                "type": float,
                "default": None,
                "help": (
                    "Override the temporal Gap observer confidence threshold. "
                    "P2.5/P3 controlled evaluation uses the checkpoint-audited "
                    "value 0.60."
                ),
            },
            {
                "name": "--max_plot_steps",
                "type": int,
                "default": 10000,
                "help": "Maximum telemetry rows retained for plots and joint summary.",
            },
            {
                "name": "--output_dir",
                "type": str,
                "default": None,
                "help": "Output directory; defaults to the checkpoint run directory.",
            },
            {
                "name": "--slow",
                "type": float,
                "default": 0.0,
                "help": "Optional sleep duration after every simulation step.",
            },
            {
                "name": "--no_camera_follow",
                "action": "store_true",
                "default": False,
                "help": "Disable viewer camera tracking.",
            },
            {
                "name": "--no_plots",
                "action": "store_true",
                "default": False,
                "help": "Do not generate PNG diagnostic plots.",
            },
        ]
    )
    if args.task == "anymal_c_flat":
        args.task = "go2_leap"
    play(args)
