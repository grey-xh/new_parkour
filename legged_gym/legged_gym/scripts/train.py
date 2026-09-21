# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
np.float = np.float32
import hashlib
import os
import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args
from legged_gym.utils.helpers import set_seed, update_cfg_from_args
from legged_gym.utils.task_registry import task_registry
import torch
import wandb

from legged_gym.debugger import break_into_debugger


def _segment_size(shape):
    return int(np.prod(shape))


def _expected_actor_component_order(env_cfg):
    """Return the live environment's actor-observation concatenation order."""

    components = list(env_cfg.env.obs_components)
    if "proprioception" in components:
        components.remove("proprioception")
        components = [
            "lin_vel",
            "ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos",
            "dof_vel",
            "last_actions",
        ] + components
    return components


def _find_dataset_metadata(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()
    direct = data_dir / "metadata.json"
    if direct.is_file():
        return direct
    candidates = sorted(data_dir.rglob("metadata.json"))
    if not candidates:
        raise FileNotFoundError(
            "No metadata.json found below dataset directory {}".format(
                data_dir
            )
        )
    return candidates[0]


def _tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _initialize_from_reactive_checkpoint(ppo_runner, checkpoint_path):
    """Copy only the lossless T3 control path into a TTBE policy."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise KeyError("Reactive checkpoint has no model_state_dict")
    source = checkpoint["model_state_dict"]
    actor_critic = ppo_runner.alg.actor_critic
    target = actor_critic.state_dict()
    shared_prefixes = (
        "encoders.0.",
        "memory_s.",
        "state_estimator.",
        "memory_a.",
        "actor.",
    )

    selected = {
        name: value
        for name, value in source.items()
        if name == "std" or name.startswith(shared_prefixes)
    }
    if not selected:
        raise RuntimeError("Reactive checkpoint contains no shared control tensors")
    for prefix in shared_prefixes:
        if not any(name.startswith(prefix) for name in selected):
            raise RuntimeError(
                "Reactive checkpoint is missing required shared prefix {}"
                .format(prefix)
            )

    target_shared = {
        name for name in target
        if name == "std" or name.startswith(shared_prefixes)
    }
    missing = sorted(target_shared - set(selected))
    unexpected = sorted(set(selected) - target_shared)
    if missing or unexpected:
        raise RuntimeError(
            "Reactive/TTBE shared-key mismatch: missing={}, unexpected={}"
            .format(missing, unexpected)
        )

    copied = []
    with torch.no_grad():
        for name, source_value in selected.items():
            target_value = target[name]
            if target_value.shape != source_value.shape:
                raise ValueError(
                    "Reactive/TTBE shape mismatch for {}: {} != {}"
                    .format(
                        name,
                        tuple(source_value.shape),
                        tuple(target_value.shape),
                    )
                )
            target_value.copy_(source_value.to(
                device=target_value.device,
                dtype=target_value.dtype,
            ))
            if not torch.equal(target_value.detach().cpu(), source_value.detach().cpu()):
                raise RuntimeError("Reactive tensor copy is not exact: {}".format(name))
            copied.append({
                "name": name,
                "shape": list(source_value.shape),
                "sha256": _tensor_sha256(source_value),
            })

    if hasattr(actor_critic, "initialize_analytic_height_encoder"):
        teacher = getattr(ppo_runner.alg, "teacher_actor_critic", None)
        teacher_encoders = getattr(teacher, "encoders", None)
        if teacher_encoders is None or len(teacher_encoders) != 1:
            raise ValueError(
                "Reactive-to-TTBE migration requires one teacher terrain encoder"
            )
        actor_critic.initialize_analytic_height_encoder(teacher_encoders[0])

    if not hasattr(actor_critic, "set_belief_fusion_alpha"):
        raise ValueError("Reactive-to-TTBE migration requires an alpha-zero policy")
    actor_critic.set_belief_fusion_alpha(0.0)
    if float(actor_critic.belief_fusion_alpha.item()) != 0.0:
        raise RuntimeError("Reactive-to-TTBE migration did not preserve alpha=0")

    audit = {
        "source_checkpoint": str(Path(checkpoint_path).resolve()),
        "source_iteration": int(checkpoint.get("iter", -1)),
        "copied_tensor_count": len(copied),
        "copied_tensors": copied,
        "ignored_source_keys": sorted(set(source) - set(selected)),
        "new_ttbe_keys": sorted(set(target) - target_shared),
        "belief_fusion_alpha": 0.0,
        "shared_copy_exact": True,
    }
    audit_path = Path(ppo_runner.log_dir) / "reactive_migration_audit.json"
    with audit_path.open("w") as stream:
        json.dump(audit, stream, indent=2)
    print(
        "Initialized TTBE from reactive checkpoint: {} exact shared tensors; "
        "audit={}".format(len(copied), audit_path)
    )
    return audit


class OfflineDatasetEnv:
    """Minimal VecEnv interface for pure RolloutDataset pretraining.

    TwoStageRunner with ``pretrain_iterations < 0`` never steps the simulator:
    every transition comes from RolloutDataset.  Creating Isaac Gym, PhysX and
    one depth camera per environment is therefore unnecessary for this stage.
    This interface preserves the exact observation/action dimensions used to
    build the student while avoiding simulator and camera allocation.
    """

    def __init__(self, env_cfg, train_cfg, device):
        data_dirs = train_cfg.runner.pretrain_dataset.data_dir
        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        elif not isinstance(data_dirs, (tuple, list)) or not data_dirs:
            raise ValueError(
                "offline dataset-only training needs at least one data_dir"
            )

        metadata_paths = []
        observation_layouts = []
        for data_dir in dict.fromkeys(data_dirs):
            metadata_path = _find_dataset_metadata(data_dir)
            with metadata_path.open("r") as f:
                metadata = json.load(f, object_pairs_hook=OrderedDict)
            if "obs_segments" not in metadata:
                raise KeyError(
                    "{} has no obs_segments".format(metadata_path)
                )
            metadata_paths.append(metadata_path)
            observation_layouts.append(
                OrderedDict(
                    (name, tuple(shape))
                    for name, shape in metadata["obs_segments"].items()
                )
            )

        self.obs_segments = observation_layouts[0]
        expected_component_order = _expected_actor_component_order(env_cfg)
        dataset_component_order = list(self.obs_segments)
        if dataset_component_order != expected_component_order:
            raise ValueError(
                "Offline dataset observation order does not match the live "
                "environment. Dataset: {}; environment: {}. Regenerate the "
                "dataset split without sorting metadata keys.".format(
                    dataset_component_order,
                    expected_component_order,
                )
            )
        for metadata_path, layout in zip(
            metadata_paths[1:],
            observation_layouts[1:],
        ):
            if layout != self.obs_segments:
                raise ValueError(
                    "Observation layout mismatch in {}".format(metadata_path)
                )

        teacher_segments = train_cfg.algorithm.teacher_policy.obs_segments
        self.privileged_obs_segments = OrderedDict(
            (name, tuple(shape))
            for name, shape in teacher_segments.items()
        )
        self.num_envs = int(env_cfg.env.num_envs)
        self.num_obs = sum(
            _segment_size(shape) for shape in self.obs_segments.values()
        )
        self.num_privileged_obs = sum(
            _segment_size(shape)
            for shape in self.privileged_obs_segments.values()
        )
        self.num_actions = int(env_cfg.env.num_actions)
        self.device = torch.device(device)
        self.max_episode_length = 1
        self.episode_length_buf = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self._observations = torch.zeros(
            self.num_envs,
            self.num_obs,
            dtype=torch.float32,
            device=self.device,
        )
        self._privileged_observations = torch.zeros(
            self.num_envs,
            self.num_privileged_obs,
            dtype=torch.float32,
            device=self.device,
        )
        print(
            "OfflineDatasetEnv: {} envs, {} actor obs, {} critic obs, "
            "{} actions; no Isaac Gym simulator or cameras".format(
                self.num_envs,
                self.num_obs,
                self.num_privileged_obs,
                self.num_actions,
            )
        )

    def reset(self):
        self.episode_length_buf.zero_()
        return self._observations, self._privileged_observations

    def get_observations(self):
        return self._observations

    def get_privileged_observations(self):
        return self._privileged_observations


def train(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    teacher_checkpoint_path = getattr(
        args, "teacher_checkpoint_path", None
    )
    if teacher_checkpoint_path is not None:
        teacher_checkpoint_path = Path(
            teacher_checkpoint_path
        ).expanduser().resolve()
        if not teacher_checkpoint_path.is_file():
            raise FileNotFoundError(
                "Teacher checkpoint does not exist: {}".format(
                    teacher_checkpoint_path
                )
            )
        train_cfg.algorithm.teacher_ac_path = str(
            teacher_checkpoint_path
        )
        print(
            "[CONFIG] distillation teacher checkpoint:",
            teacher_checkpoint_path,
        )
    # ``make_env`` is called before ``make_alg_runner``.  The common helper
    # applies ``--seed`` to the training config only, so without synchronizing
    # it here every supposedly independent online PPO run creates its terrain,
    # sensor latency and domain randomization with the task default seed.
    if args.seed is not None:
        train_cfg.seed = args.seed
        env_cfg.seed = args.seed
    # Dynamics-axis curriculum for T6 robustness adaptation.  These switches
    # only remove named randomization axes; omitted axes keep the task's
    # configured ranges and the final acceptance still uses the full domain.
    for axis, attribute in (
        ("friction", "randomize_friction"),
        ("mass", "randomize_base_mass"),
        ("com", "randomize_com"),
        ("motor", "randomize_motor"),
    ):
        if getattr(args, "disable_{}_randomization".format(axis), False):
            if hasattr(env_cfg.domain_rand, attribute):
                setattr(env_cfg.domain_rand, attribute, False)
    com_randomization_scale = getattr(
        args, "com_randomization_scale", None
    )
    if com_randomization_scale is not None:
        com_randomization_scale = float(com_randomization_scale)
        if not 0.0 < com_randomization_scale <= 1.0:
            raise ValueError(
                "--com_randomization_scale must be in (0, 1]"
            )
        if not hasattr(env_cfg.domain_rand, "com_range"):
            raise ValueError(
                "--com_randomization_scale requires domain_rand.com_range"
            )
        for coordinate in ("x", "y", "z"):
            interval = getattr(env_cfg.domain_rand.com_range, coordinate)
            setattr(
                env_cfg.domain_rand.com_range,
                coordinate,
                [
                    float(endpoint) * com_randomization_scale
                    for endpoint in interval
                ],
            )
    direct_checkpoint_path = getattr(args, "checkpoint_path", None)
    reactive_checkpoint_path = getattr(
        args, "initialize_reactive_checkpoint", None
    )
    if reactive_checkpoint_path is not None:
        reactive_checkpoint_path = Path(
            reactive_checkpoint_path
        ).expanduser().resolve()
        if not reactive_checkpoint_path.is_file():
            raise FileNotFoundError(
                "Reactive initialization checkpoint does not exist: {}"
                .format(reactive_checkpoint_path)
            )
        if (
            direct_checkpoint_path is not None
            or args.resume
            or args.load_run is not None
            or args.checkpoint is not None
            or getattr(args, "initialize_teacher_backbone", False)
        ):
            raise ValueError(
                "--initialize_reactive_checkpoint cannot be combined with "
                "checkpoint resume/direct load or --initialize_teacher_backbone"
            )
        train_cfg.runner.resume = False
        train_cfg.runner.load_optimizer = False
    if direct_checkpoint_path is not None:
        direct_checkpoint_path = Path(
            direct_checkpoint_path
        ).expanduser().resolve()
        if not direct_checkpoint_path.is_file():
            raise FileNotFoundError(
                "Training checkpoint does not exist: {}".format(
                    direct_checkpoint_path
                )
            )
        if args.resume or args.load_run is not None or args.checkpoint is not None:
            raise ValueError(
                "--checkpoint_path cannot be combined with --resume, "
                "--load_run or --checkpoint"
            )
        train_cfg.runner.resume = False
    if getattr(args, "disable_ckpt_manipulator", False):
        # Student-to-student continuation must preserve the trained visual
        # encoder.  replace_encoder0 is only valid for the initial
        # teacher-to-student warm start.
        train_cfg.runner.ckpt_manipulator = None
    dataset_dirs = getattr(args, "dataset_dir", None)
    if dataset_dirs:
        train_cfg.runner.pretrain_dataset.data_dir = (
            dataset_dirs[0]
            if len(dataset_dirs) == 1
            else dataset_dirs
        )
    keep_latest_n_trajs = getattr(args, "keep_latest_n_trajs", None)
    if keep_latest_n_trajs is not None:
        train_cfg.runner.pretrain_dataset.keep_latest_n_trajs = (
            keep_latest_n_trajs
        )
    if getattr(args, "start_at_trajectory_beginning", False):
        # A recurrent student needs its hidden state to evolve from the
        # episode reset. Starting halfway through a recorded trajectory with
        # a zero GRU state creates an observation/history mismatch.
        train_cfg.runner.pretrain_dataset.starting_frame_range = [0, 1]
    distill_target = getattr(args, "distill_target", None)
    if distill_target is not None:
        supported_targets = {
            "real",
            "mse_sum",
            "l1",
            "tanh",
            "scaled_tanh",
            "max_log_prob",
        }
        if distill_target not in supported_targets:
            raise ValueError(
                "--distill_target must be one of {}".format(
                    ", ".join(sorted(supported_targets))
                )
            )
        train_cfg.algorithm.distill_target = distill_target
    num_mini_batches = getattr(args, "num_mini_batches", None)
    if num_mini_batches is not None:
        if num_mini_batches < 1:
            raise ValueError("--num_mini_batches must be positive")
        train_cfg.algorithm.num_mini_batches = num_mini_batches
    num_learning_epochs = getattr(args, "num_learning_epochs", None)
    if num_learning_epochs is not None:
        if num_learning_epochs < 1:
            raise ValueError("--num_learning_epochs must be positive")
        train_cfg.algorithm.num_learning_epochs = num_learning_epochs
    learning_rate = getattr(args, "learning_rate", None)
    if learning_rate is not None:
        if learning_rate <= 0.0:
            raise ValueError("--learning_rate must be positive")
        train_cfg.algorithm.learning_rate = learning_rate
    distillation_loss_coef = getattr(args, "distillation_loss_coef", None)
    if distillation_loss_coef is not None:
        if distillation_loss_coef < 0.0:
            raise ValueError("--distillation_loss_coef must be non-negative")
        train_cfg.algorithm.distillation_loss_coef = distillation_loss_coef
    critical_action_loss_weight = getattr(
        args, "critical_action_loss_weight", None
    )
    if critical_action_loss_weight is not None:
        if critical_action_loss_weight < 1.0:
            raise ValueError(
                "--critical_action_loss_weight must be at least 1"
            )
        train_cfg.algorithm.critical_action_loss_weight = (
            critical_action_loss_weight
        )
    for option_name in (
        "critical_gap_near_min",
        "critical_gap_near_max",
    ):
        option_value = getattr(args, option_name, None)
        if option_value is not None:
            setattr(train_cfg.algorithm, option_name, float(option_value))
    if (
        float(getattr(train_cfg.algorithm, "critical_gap_near_max", 1.5))
        <= float(getattr(train_cfg.algorithm, "critical_gap_near_min", -0.5))
    ):
        raise ValueError(
            "--critical_gap_near_max must exceed --critical_gap_near_min"
        )
    action_anchor_loss_coef = getattr(
        args, "action_anchor_loss_coef", None
    )
    if action_anchor_loss_coef is not None:
        if action_anchor_loss_coef < 0.0:
            raise ValueError(
                "--action_anchor_loss_coef must be non-negative"
            )
        train_cfg.algorithm.action_anchor_loss_coef = float(
            action_anchor_loss_coef
        )
    action_anchor_beta = getattr(args, "action_anchor_beta", None)
    if action_anchor_beta is not None:
        if action_anchor_beta <= 0.0:
            raise ValueError("--action_anchor_beta must be positive")
        train_cfg.algorithm.action_anchor_beta = float(action_anchor_beta)
    action_anchor_critical_scale = getattr(
        args, "action_anchor_critical_scale", None
    )
    if action_anchor_critical_scale is not None:
        if not 0.0 <= action_anchor_critical_scale <= 1.0:
            raise ValueError(
                "--action_anchor_critical_scale must be in [0, 1]"
            )
        train_cfg.algorithm.action_anchor_critical_scale = float(
            action_anchor_critical_scale
        )
    gap1_action_delta_loss_coef = getattr(
        args, "gap1_action_delta_loss_coef", None
    )
    if gap1_action_delta_loss_coef is not None:
        if gap1_action_delta_loss_coef < 0.0:
            raise ValueError(
                "--gap1_action_delta_loss_coef must be non-negative"
            )
        train_cfg.algorithm.gap1_action_delta_loss_coef = float(
            gap1_action_delta_loss_coef
        )
    gap1_action_delta_offphase_only = bool(getattr(
        args, "gap1_action_delta_offphase_only", False
    ))
    if gap1_action_delta_offphase_only:
        train_cfg.algorithm.gap1_action_delta_offphase_only = True
    gap1_teacher_action_loss_coef = getattr(
        args, "gap1_teacher_action_loss_coef", None
    )
    if gap1_teacher_action_loss_coef is not None:
        if gap1_teacher_action_loss_coef < 0.0:
            raise ValueError(
                "--gap1_teacher_action_loss_coef must be non-negative"
            )
        train_cfg.algorithm.gap1_teacher_action_loss_coef = float(
            gap1_teacher_action_loss_coef
        )
    gap1_teacher_only = bool(getattr(args, "gap1_teacher_only", False))
    dynamics_belief_loss_coef = getattr(
        args, "dynamics_belief_loss_coef", None
    )
    if dynamics_belief_loss_coef is not None:
        if dynamics_belief_loss_coef < 0.0:
            raise ValueError(
                "--dynamics_belief_loss_coef must be non-negative"
            )
        train_cfg.algorithm.dynamics_belief_loss_coef = float(
            dynamics_belief_loss_coef
        )
    dynamics_belief_loss_beta = getattr(
        args, "dynamics_belief_loss_beta", None
    )
    if dynamics_belief_loss_beta is not None:
        if dynamics_belief_loss_beta <= 0.0:
            raise ValueError(
                "--dynamics_belief_loss_beta must be positive"
            )
        train_cfg.algorithm.dynamics_belief_loss_beta = float(
            dynamics_belief_loss_beta
        )
    dynamics_belief_warmup_steps = getattr(
        args, "dynamics_belief_warmup_steps", None
    )
    if dynamics_belief_warmup_steps is not None:
        if dynamics_belief_warmup_steps < 0:
            raise ValueError(
                "--dynamics_belief_warmup_steps must be non-negative"
            )
        train_cfg.algorithm.dynamics_belief_warmup_steps = int(
            dynamics_belief_warmup_steps
        )
    distill_latent_coef = getattr(args, "distill_latent_coef", None)
    if distill_latent_coef is not None:
        if distill_latent_coef < 0.0:
            raise ValueError("--distill_latent_coef must be non-negative")
        train_cfg.algorithm.distill_latent_coef = distill_latent_coef
    terrain_latent_loss_coef = getattr(
        args, "terrain_latent_loss_coef", None
    )
    if terrain_latent_loss_coef is not None:
        if terrain_latent_loss_coef < 0.0:
            raise ValueError("--terrain_latent_loss_coef must be non-negative")
        train_cfg.algorithm.terrain_latent_loss_coef = (
            terrain_latent_loss_coef
        )
    terrain_teacher_forcing_prob = getattr(
        args, "terrain_teacher_forcing_prob", None
    )
    if terrain_teacher_forcing_prob is not None:
        if not 0.0 <= terrain_teacher_forcing_prob <= 1.0:
            raise ValueError(
                "--terrain_teacher_forcing_prob must be in [0, 1]"
            )
        train_cfg.algorithm.terrain_teacher_forcing_prob = (
            terrain_teacher_forcing_prob
        )
    base_height_loss_coef = getattr(args, "base_height_loss_coef", None)
    if base_height_loss_coef is not None:
        if base_height_loss_coef < 0.0:
            raise ValueError("--base_height_loss_coef must be non-negative")
        train_cfg.algorithm.base_height_loss_coef = base_height_loss_coef
    ego_motion_loss_coef = getattr(args, "ego_motion_loss_coef", None)
    if ego_motion_loss_coef is not None:
        if ego_motion_loss_coef < 0.0:
            raise ValueError("--ego_motion_loss_coef must be non-negative")
        train_cfg.algorithm.ego_motion_loss_coef = ego_motion_loss_coef
    motion_uncertainty_loss_coef = getattr(
        args, "motion_uncertainty_loss_coef", None
    )
    if motion_uncertainty_loss_coef is not None:
        if motion_uncertainty_loss_coef < 0.0:
            raise ValueError(
                "--motion_uncertainty_loss_coef must be non-negative"
            )
        train_cfg.algorithm.motion_uncertainty_loss_coef = (
            motion_uncertainty_loss_coef
        )
    for name in ("visual_gap_label_min_x", "visual_gap_label_max_x"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(train_cfg.algorithm, name, value)
    for name in (
        "gap_visual_loss_coef",
        "gap_visibility_loss_coef",
        "gap_memory_loss_coef",
        "gap_fused_loss_coef",
        "gap_takeoff_loss_coef",
        "gap_takeoff_tail_loss_coef",
        "gap_takeoff_event_tail_loss_coef",
        "gap_course_order_loss_coef",
        "reliability_gate_loss_coef",
        "depth_quality_loss_coef",
        "depth_frame_loss_coef",
        "visual_height_loss_coef",
        "visual_height_positive_weight",
    ):
        value = getattr(args, name, None)
        if value is not None:
            if value < 0.0:
                raise ValueError("--{} must be non-negative".format(name))
            setattr(train_cfg.algorithm, name, value)
    gap_takeoff_tail_fraction = getattr(
        args, "gap_takeoff_tail_fraction", None
    )
    if gap_takeoff_tail_fraction is not None:
        if not 0.0 < gap_takeoff_tail_fraction <= 1.0:
            raise ValueError(
                "--gap_takeoff_tail_fraction must be in (0, 1]"
            )
        train_cfg.algorithm.gap_takeoff_tail_fraction = float(
            gap_takeoff_tail_fraction
        )
    gap_takeoff_gap1_weight = getattr(
        args, "gap_takeoff_gap1_weight", None
    )
    if gap_takeoff_gap1_weight is not None:
        if gap_takeoff_gap1_weight <= 0.0:
            raise ValueError(
                "--gap_takeoff_gap1_weight must be positive"
            )
        train_cfg.algorithm.gap_takeoff_gap1_weight = float(
            gap_takeoff_gap1_weight
        )
    gap_course_order_margin = getattr(
        args, "gap_course_order_margin", None
    )
    if gap_course_order_margin is not None:
        if gap_course_order_margin < 0.0:
            raise ValueError(
                "--gap_course_order_margin must be non-negative"
            )
        train_cfg.algorithm.gap_course_order_margin = float(
            gap_course_order_margin
        )
    save_interval = getattr(args, "save_interval", None)
    if save_interval is not None:
        if save_interval < 1:
            raise ValueError("--save_interval must be positive")
        train_cfg.runner.save_interval = save_interval

    freeze_teacher_backbone = getattr(
        args,
        "freeze_teacher_backbone",
        False,
    )
    train_student_adapters = getattr(
        args,
        "train_student_adapters",
        False,
    )
    train_velocity_estimator_adapter = getattr(
        args,
        "train_velocity_estimator_adapter",
        False,
    )
    train_visual_actor_adapter = getattr(
        args,
        "train_visual_actor_adapter",
        False,
    )
    train_visual_policy = getattr(
        args,
        "train_visual_policy",
        False,
    )
    train_dynamics_policy = getattr(
        args,
        "train_dynamics_policy",
        False,
    )
    train_terrain_residual = getattr(
        args,
        "train_terrain_residual",
        False,
    )
    train_base_height_head = getattr(
        args,
        "train_base_height_head",
        False,
    )
    train_ego_motion_head = getattr(
        args,
        "train_ego_motion_head",
        False,
    )
    train_gap_perception = getattr(
        args,
        "train_gap_perception",
        False,
    )
    train_multi_gap_interval = getattr(
        args,
        "train_multi_gap_interval",
        False,
    )
    train_temporal_belief = getattr(
        args,
        "train_temporal_belief",
        False,
    )
    train_temporal_course_residual = getattr(
        args,
        "train_temporal_course_residual",
        False,
    )
    freeze_temporal_ego_motion = getattr(
        args, "freeze_temporal_ego_motion", False
    )
    if freeze_temporal_ego_motion and not train_temporal_belief:
        raise ValueError(
            "--freeze_temporal_ego_motion requires --train_temporal_belief"
        )
    train_belief_residual_control = getattr(
        args,
        "train_belief_residual_control",
        False,
    )
    train_gap1_phase_residual_control = getattr(
        args,
        "train_gap1_phase_residual_control",
        False,
    )
    train_dynamics_belief_control = getattr(
        args,
        "train_dynamics_belief_control",
        False,
    )
    train_compact_reward_critic = getattr(
        args,
        "train_compact_reward_critic",
        False,
    )
    train_compact_reward_action_head = getattr(
        args,
        "train_compact_reward_action_head",
        False,
    )
    train_visual_height_bridge = getattr(
        args,
        "train_visual_height_bridge",
        False,
    )
    train_actor_for_terrain = getattr(
        args,
        "train_actor_for_terrain",
        False,
    )
    train_action_head = getattr(
        args,
        "train_action_head",
        False,
    )
    selective_modes = sum(
        bool(mode)
        for mode in (
            freeze_teacher_backbone,
            train_student_adapters,
            train_velocity_estimator_adapter,
            train_visual_actor_adapter,
            train_visual_policy,
            train_dynamics_policy,
            train_terrain_residual,
            train_base_height_head,
            train_ego_motion_head,
            train_gap_perception,
            train_multi_gap_interval,
            train_temporal_belief,
            train_temporal_course_residual,
            train_belief_residual_control,
            train_gap1_phase_residual_control,
            train_dynamics_belief_control,
            train_compact_reward_critic,
            train_compact_reward_action_head,
            train_visual_height_bridge,
            train_actor_for_terrain,
            train_action_head,
        )
    )
    if selective_modes > 1:
        raise ValueError(
            "Selective training mode flags are mutually exclusive"
        )
    if freeze_teacher_backbone:
        # Persist the training mode in config.json for provenance. The runner
        # itself ignores this field; freezing is applied after checkpoint load.
        train_cfg.runner.freeze_teacher_backbone = True
    if train_student_adapters:
        train_cfg.runner.train_student_adapters = True
    if train_velocity_estimator_adapter:
        train_cfg.runner.train_velocity_estimator_adapter = True
    if train_visual_actor_adapter:
        train_cfg.runner.train_visual_actor_adapter = True
    if train_dynamics_policy:
        train_cfg.runner.train_dynamics_policy = True
    if train_terrain_residual:
        train_cfg.runner.train_terrain_residual = True
    if train_base_height_head:
        train_cfg.runner.train_base_height_head = True
    if train_ego_motion_head:
        train_cfg.runner.train_ego_motion_head = True
    if train_gap_perception:
        train_cfg.runner.train_gap_perception = True
    if train_multi_gap_interval:
        train_cfg.runner.train_multi_gap_interval = True
    if train_temporal_belief:
        train_cfg.runner.train_temporal_belief = True
    if train_temporal_course_residual:
        train_cfg.runner.train_temporal_course_residual = True
    if train_belief_residual_control:
        alpha = getattr(args, "belief_fusion_alpha", None)
        if alpha is None or not 0.0 < alpha <= 0.05:
            raise ValueError(
                "--train_belief_residual_control requires "
                "--belief_fusion_alpha in (0, 0.05]"
            )
        train_cfg.runner.train_belief_residual_control = True
        train_cfg.runner.runner_class_name = "OnPolicyRunner"
        train_cfg.runner_class_name = "OnPolicyRunner"
        train_cfg.policy.belief_fusion_alpha = float(alpha)
        train_cfg.policy.use_temporal_gap_geometry_observer = True
        threshold = getattr(
            args, "temporal_gap_confidence_threshold", None
        )
        if threshold is not None:
            if not 0.0 < threshold < 1.0:
                raise ValueError(
                    "--temporal_gap_confidence_threshold must be in (0, 1)"
                )
            train_cfg.policy.temporal_gap_confidence_threshold = threshold
        # P3.3 is outcome-driven residual PPO.  The compact-task privileged
        # teacher failed its own Gap2 phase audit and must neither control the
        # robot nor contribute an imitation gradient.
        train_cfg.algorithm.using_ppo = True
        train_cfg.algorithm.teacher_act_prob = 0.0
        train_cfg.algorithm.distillation_loss_coef = 0.0
        train_cfg.algorithm.value_loss_coef = 0.0
        train_cfg.algorithm.schedule = "fixed"
    if train_gap1_phase_residual_control:
        alpha = getattr(args, "belief_fusion_alpha", None)
        if alpha is None or not 0.0 < alpha <= 0.05:
            raise ValueError(
                "--train_gap1_phase_residual_control requires "
                "--belief_fusion_alpha in (0, 0.05]"
            )
        train_cfg.runner.train_gap1_phase_residual_control = True
        train_cfg.runner.runner_class_name = "OnPolicyRunner"
        train_cfg.runner_class_name = "OnPolicyRunner"
        train_cfg.policy.belief_fusion_alpha = float(alpha)
        train_cfg.policy.gap1_phase_adapter_alpha = 1.0
        train_cfg.policy.use_temporal_gap_geometry_observer = True
        if gap1_teacher_only and not (
            float(train_cfg.algorithm.gap1_teacher_action_loss_coef) > 0.0
        ):
            raise ValueError(
                "--gap1_teacher_only requires a positive "
                "--gap1_teacher_action_loss_coef"
            )
        train_cfg.algorithm.using_ppo = not gap1_teacher_only
        train_cfg.algorithm.teacher_act_prob = 0.0
        train_cfg.algorithm.distillation_loss_coef = 0.0
        train_cfg.algorithm.value_loss_coef = 0.0
        train_cfg.algorithm.schedule = "fixed"
    if train_dynamics_belief_control:
        alpha = getattr(args, "dynamics_fusion_alpha", None)
        if alpha is None or not 0.0 < float(alpha) <= 1.0:
            raise ValueError(
                "--train_dynamics_belief_control requires "
                "--dynamics_fusion_alpha in (0, 1]"
            )
        train_cfg.runner.train_dynamics_belief_control = True
        train_cfg.policy.use_dynamics_belief_adapter = True
        train_cfg.policy.dynamics_fusion_alpha = float(alpha)
        residual_scale = getattr(args, "dynamics_residual_scale", None)
        if residual_scale is not None:
            if not 0.0 < float(residual_scale) <= 1.0:
                raise ValueError(
                    "--dynamics_residual_scale must be in (0, 1]"
                )
            train_cfg.policy.dynamics_residual_scale = float(
                residual_scale
            )
        # Online DAgger supplies exact-teacher action labels, while the
        # simulator-only dynamics label supervises the explicit bottleneck.
        train_cfg.algorithm.using_ppo = False
        train_cfg.algorithm.teacher_act_prob = 0.0
        if float(getattr(
            train_cfg.algorithm, "dynamics_belief_loss_coef", 0.0
        )) == 0.0:
            train_cfg.algorithm.dynamics_belief_loss_coef = 1.0
        train_cfg.algorithm.value_loss_coef = 0.0
        train_cfg.algorithm.schedule = "fixed"
    if (
        (gap1_teacher_only or gap1_action_delta_offphase_only)
        and not train_gap1_phase_residual_control
    ):
        raise ValueError(
            "Gap1 teacher-only/off-phase controls require "
            "--train_gap1_phase_residual_control"
        )
    if train_compact_reward_critic:
        # The critic is not part of deployment action inference.  This mode
        # adapts value estimates to the strict compact-course reward while
        # preserving the complete Student action path bitwise.
        train_cfg.runner.train_compact_reward_critic = True
        train_cfg.runner.runner_class_name = "OnPolicyRunner"
        train_cfg.runner_class_name = "OnPolicyRunner"
        train_cfg.algorithm.using_ppo = True
        train_cfg.algorithm.teacher_act_prob = 0.0
        train_cfg.algorithm.distillation_loss_coef = 0.0
        train_cfg.algorithm.value_loss_coef = 1.0
        train_cfg.algorithm.schedule = "fixed"
    if train_compact_reward_action_head:
        # Second stage of compact-reward optimization.  Load a checkpoint
        # whose critic was adapted by --train_compact_reward_critic, keep that
        # critic and the complete perception/recurrent path frozen, and make a
        # rollback-safe PPO update to only the final action MLP.  An explicit
        # frozen-action anchor is required below so this mode cannot silently
        # turn into unconstrained end-to-end PPO.
        if direct_checkpoint_path is None:
            raise ValueError(
                "--train_compact_reward_action_head requires "
                "--checkpoint_path"
            )
        if float(getattr(
            train_cfg.algorithm, "action_anchor_loss_coef", 0.0
        )) <= 0.0:
            raise ValueError(
                "--train_compact_reward_action_head requires a positive "
                "--action_anchor_loss_coef"
            )
        train_cfg.runner.train_compact_reward_action_head = True
        train_cfg.runner.runner_class_name = "OnPolicyRunner"
        train_cfg.runner_class_name = "OnPolicyRunner"
        train_cfg.algorithm.using_ppo = True
        train_cfg.algorithm.teacher_act_prob = 0.0
        train_cfg.algorithm.distillation_loss_coef = 0.0
        train_cfg.algorithm.value_loss_coef = 0.0
        train_cfg.algorithm.schedule = "fixed"
    belief_target_course_index = getattr(
        args, "belief_target_course_index", None
    )
    if belief_target_course_index is not None:
        belief_target_course_index = int(belief_target_course_index)
        max_course_gaps = int(getattr(
            train_cfg.policy,
            "max_course_gaps",
            getattr(train_cfg.policy, "max_gap_slots", 1),
        ))
        if not 0 <= belief_target_course_index < max_course_gaps:
            raise ValueError(
                "--belief_target_course_index must be in [0, {})".format(
                    max_course_gaps
                )
            )
        train_cfg.policy.belief_target_course_index = (
            belief_target_course_index
        )
    belief_residual_near_x_cutoff = getattr(
        args, "belief_residual_near_x_cutoff", None
    )
    if belief_residual_near_x_cutoff is not None:
        belief_residual_near_x_cutoff = float(
            belief_residual_near_x_cutoff
        )
        if belief_residual_near_x_cutoff <= 0.0:
            raise ValueError(
                "--belief_residual_near_x_cutoff must be positive"
            )
        train_cfg.policy.belief_residual_near_x_cutoff = (
            belief_residual_near_x_cutoff
        )
    for name in (
        "gap1_phase_near_x_start",
        "gap1_phase_far_x_end",
        "gap1_phase_gate_temperature",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(train_cfg.policy, name, float(value))
    gap1_phase_residual_scale = getattr(
        args, "gap1_phase_residual_scale", None
    )
    if gap1_phase_residual_scale is not None:
        if not 0.0 <= float(gap1_phase_residual_scale) <= 1.0:
            raise ValueError(
                "--gap1_phase_residual_scale must be in [0, 1]"
            )
        train_cfg.policy.gap1_phase_residual_scale = float(
            gap1_phase_residual_scale
        )
    if train_gap1_phase_residual_control:
        if float(train_cfg.policy.gap1_phase_gate_temperature) <= 0.0:
            raise ValueError(
                "--gap1_phase_gate_temperature must be positive"
            )
        if (
            float(train_cfg.policy.gap1_phase_near_x_start)
            <= float(train_cfg.policy.gap1_phase_far_x_end)
        ):
            raise ValueError(
                "Gap1 phase near-x start must exceed its far-x end"
            )
    if getattr(args, "regular_gap_prior", False):
        train_cfg.policy.use_regular_gap_prior = True
    if train_visual_height_bridge:
        train_cfg.runner.train_visual_height_bridge = True
    if train_actor_for_terrain:
        train_cfg.runner.train_actor_for_terrain = True
    if train_action_head:
        train_cfg.runner.train_action_head = True
    if getattr(args, "online_dagger", False):
        # A resumed checkpoint already has an iteration number greater than
        # zero.  Setting the boundary to zero makes TwoStageRunner collect
        # transitions from the real simulator immediately: the student action
        # drives the robot and the privileged teacher supplies only the label.
        train_cfg.runner.pretrain_iterations = 0
    safe_control_ppo = getattr(args, "safe_control_ppo", False)
    if safe_control_ppo:
        if not (
            train_action_head
            or train_actor_for_terrain
            or train_dynamics_policy
        ):
            raise ValueError(
                "--safe_control_ppo requires --train_action_head or "
                "--train_actor_for_terrain or --train_dynamics_policy"
            )
        train_cfg.runner.safe_control_ppo = True
        train_cfg.runner.runner_class_name = "OnPolicyRunner"
        train_cfg.runner_class_name = "OnPolicyRunner"
        train_cfg.algorithm.using_ppo = True
        train_cfg.algorithm.teacher_act_prob = 0.0
        train_cfg.algorithm.distillation_loss_coef = 0.0
        train_cfg.algorithm.value_loss_coef = 0.0
        train_cfg.algorithm.schedule = "fixed"
        velocity_penalty = float(getattr(
            args, "safe_dof_vel_limit_penalty", -2.0,
        ))
        if velocity_penalty >= 0.0:
            raise ValueError(
                "--safe_dof_vel_limit_penalty must be negative"
            )
        env_cfg.rewards.scales.dof_vel_limits = velocity_penalty
    teacher_act_prob = getattr(args, "teacher_act_prob", None)
    if teacher_act_prob is not None:
        if not 0.0 <= teacher_act_prob <= 1.0:
            raise ValueError("--teacher_act_prob must be in [0, 1]")
        train_cfg.algorithm.teacher_act_prob = teacher_act_prob
    if selective_modes:
        # Selective stages rebuild an optimizer with a different parameter
        # group after loading. Restoring the preceding stage's optimizer would
        # either mismatch group sizes or carry stale moments for frozen parts.
        train_cfg.runner.load_optimizer = False

    initialize_teacher_backbone = getattr(
        args, "initialize_teacher_backbone", False
    )
    if initialize_teacher_backbone:
        train_cfg.runner.initialize_teacher_backbone = True
        train_cfg.runner.load_optimizer = False

    if getattr(args, "offline_dataset_only", False):
        env_cfg, train_cfg = update_cfg_from_args(
            env_cfg,
            train_cfg,
            args,
        )
        if getattr(train_cfg, "runner_class_name", None) != "TwoStageRunner":
            raise ValueError(
                "--offline_dataset_only requires runner_class_name=TwoStageRunner"
            )
        if train_cfg.runner.pretrain_iterations >= 0:
            raise ValueError(
                "--offline_dataset_only requires pretrain_iterations < 0"
            )
        if train_cfg.runner.pretrain_dataset.dataset_loops >= 0:
            raise ValueError(
                "--offline_dataset_only requires dataset_loops < 0 so the "
                "runner never falls back to env.step()"
            )
        # The simulator path seeds in make_env(); offline training bypasses
        # it and must seed before policy construction and dataset shuffling.
        set_seed(train_cfg.seed)
        env = OfflineDatasetEnv(
            env_cfg=env_cfg,
            train_cfg=train_cfg,
            device=args.rl_device,
        )
    else:
        env, env_cfg = task_registry.make_env(
            name=args.task,
            args=args,
            env_cfg=env_cfg,
        )
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        args=args,
        train_cfg=train_cfg,
        env_cfg=env_cfg,
    )

    if direct_checkpoint_path is not None:
        print("Loading exact checkpoint from: {}".format(direct_checkpoint_path))
        ppo_runner.load(str(direct_checkpoint_path), load_optimizer=False)

    if float(getattr(
        ppo_runner.alg, "action_anchor_loss_coef", 0.0
    )) > 0.0:
        if direct_checkpoint_path is None:
            raise ValueError(
                "--action_anchor_loss_coef requires --checkpoint_path so "
                "the frozen reference has an explicit source"
            )
        if not hasattr(
            ppo_runner.alg, "set_action_anchor_reference_from_current"
        ):
            raise TypeError(
                "Selected algorithm does not support action anchoring"
            )
        ppo_runner.alg.set_action_anchor_reference_from_current(
            direct_checkpoint_path
        )
        print(
            "Frozen action-anchor reference: {}".format(
                direct_checkpoint_path
            )
        )

    if initialize_teacher_backbone:
        actor_critic = ppo_runner.alg.actor_critic
        teacher_actor_critic = getattr(
            ppo_runner.alg, "teacher_actor_critic", None
        )
        if teacher_actor_critic is None:
            raise ValueError(
                "--initialize_teacher_backbone requires a teacher policy"
            )
        prefixes = (
            "actor.",
            "memory_a.",
            "memory_s.",
            "state_estimator.",
        )
        student_state = actor_critic.state_dict()
        teacher_state = teacher_actor_critic.state_dict()
        copied = []
        for name, teacher_value in teacher_state.items():
            if not name.startswith(prefixes):
                continue
            if name not in student_state:
                raise KeyError(
                    "Teacher-backbone parameter is absent from student: {}"
                    .format(name)
                )
            if student_state[name].shape != teacher_value.shape:
                raise ValueError(
                    "Teacher/student shape mismatch for {}: {} != {}"
                    .format(
                        name,
                        tuple(teacher_value.shape),
                        tuple(student_state[name].shape),
                    )
                )
            student_state[name].copy_(teacher_value)
            copied.append(name)
        if not copied:
            raise RuntimeError("No compatible teacher-backbone parameters copied")
        if hasattr(actor_critic, "initialize_analytic_height_encoder"):
            teacher_encoders = getattr(teacher_actor_critic, "encoders", None)
            if teacher_encoders is None or len(teacher_encoders) != 1:
                raise ValueError(
                    "Analytic height bridge requires exactly one teacher encoder"
                )
            actor_critic.initialize_analytic_height_encoder(
                teacher_encoders[0]
            )
            copied.extend(
                "analytic_height_encoder." + name
                for name in teacher_encoders[0].state_dict()
            )
        print(
            "Initialized student actor/estimator and terrain backbone from teacher "
            "({} tensors).".format(len(copied))
        )

    if reactive_checkpoint_path is not None:
        _initialize_from_reactive_checkpoint(
            ppo_runner, reactive_checkpoint_path
        )
        ppo_runner.current_learning_iteration = 0
        ppo_runner.save(
            os.path.join(ppo_runner.log_dir, "model_0.pt"),
            infos={
                "initialized_from_reactive": str(reactive_checkpoint_path),
            },
        )

    if selective_modes:
        actor_critic = ppo_runner.alg.actor_critic
        if not hasattr(actor_critic, "encoders") or len(actor_critic.encoders) != 1:
            raise ValueError(
                "--freeze_teacher_backbone currently requires exactly one "
                "student actor encoder"
            )
        if train_belief_residual_control:
            # The checkpoint correctly stores the rollback-safe alpha=0
            # buffer, so apply the admitted training alpha only after loading.
            actor_critic.set_belief_fusion_alpha(
                float(args.belief_fusion_alpha)
            )
        if train_gap1_phase_residual_control:
            actor_critic.set_belief_fusion_alpha(
                float(args.belief_fusion_alpha)
            )
            actor_critic.set_gap1_phase_adapter_alpha(1.0)
        if train_dynamics_belief_control:
            actor_critic.set_dynamics_fusion_alpha(
                float(args.dynamics_fusion_alpha)
            )
            if getattr(args, "dynamics_residual_scale", None) is not None:
                actor_critic.set_dynamics_residual_scale(
                    float(args.dynamics_residual_scale)
                )

        for parameter in actor_critic.parameters():
            parameter.requires_grad_(False)

        trainable_modules = []
        if train_temporal_belief:
            if not getattr(
                actor_critic, "use_dedicated_visual_gap_observer", False
            ) or not hasattr(actor_critic, "dedicated_visual_gap_observer"):
                raise ValueError(
                    "--train_temporal_belief requires the dedicated depth observer"
                )
            if not getattr(
                actor_critic, "use_temporal_gap_geometry_observer", False
            ) or not hasattr(actor_critic, "temporal_gap_geometry_observer"):
                raise ValueError(
                    "--train_temporal_belief requires an enabled temporal observer"
                )
            # P2 trains only deployable terrain-belief estimation.  In
            # particular encoders.0, memory_s, state_estimator, memory_a,
            # actor, belief_adapter and alpha remain bitwise-protected.
            temporal_belief_module_names = (
                "dedicated_visual_gap_observer",
                "temporal_gap_geometry_observer",
                "contact_state_head",
                "base_height_head",
                "depth_quality_head",
                "dynamic_gate_encoder",
                "reliability_gate",
            )
            if not freeze_temporal_ego_motion:
                temporal_belief_module_names = (
                    "ego_motion_head",
                ) + temporal_belief_module_names
            trainable_modules.extend(
                (name, getattr(actor_critic, name))
                for name in temporal_belief_module_names
            )
        elif train_temporal_course_residual:
            if not getattr(
                actor_critic, "use_temporal_gap_geometry_observer", False
            ) or not hasattr(actor_critic, "temporal_gap_geometry_observer"):
                raise ValueError(
                    "--train_temporal_course_residual requires an enabled "
                    "temporal observer"
                )
            observer = actor_critic.temporal_gap_geometry_observer
            if not hasattr(observer, "course_residual_heads"):
                raise ValueError(
                    "Temporal observer has no course residual heads"
                )
            trainable_modules.append((
                "temporal_gap_geometry_observer.course_residual_heads",
                observer.course_residual_heads,
            ))
        elif train_belief_residual_control:
            if not hasattr(actor_critic, "belief_adapter"):
                raise ValueError(
                    "--train_belief_residual_control requires belief_adapter"
                )
            trainable_modules.append((
                "belief_adapter", actor_critic.belief_adapter,
            ))
        elif train_gap1_phase_residual_control:
            if not hasattr(actor_critic, "gap1_phase_adapter"):
                raise ValueError(
                    "--train_gap1_phase_residual_control requires "
                    "actor_critic.gap1_phase_adapter"
                )
            trainable_modules.append((
                "gap1_phase_adapter", actor_critic.gap1_phase_adapter,
            ))
        elif train_dynamics_belief_control:
            for module_name in (
                "dynamics_memory",
                "dynamics_belief_head",
                "dynamics_belief_adapter",
            ):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_dynamics_belief_control requires "
                        "actor_critic.{}".format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_compact_reward_critic:
            for module_name in ("critic_encoders", "memory_c", "critic"):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_compact_reward_critic requires "
                        "actor_critic.{}".format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_compact_reward_action_head:
            if not hasattr(actor_critic, "actor"):
                raise ValueError(
                    "--train_compact_reward_action_head requires "
                    "actor_critic.actor"
                )
            trainable_modules.append(("actor", actor_critic.actor))
        elif train_visual_height_bridge:
            if not hasattr(actor_critic, "visual_height_head"):
                raise ValueError(
                    "--train_visual_height_bridge requires visual_height_head"
                )
            trainable_modules.extend((
                ("encoders.0", actor_critic.encoders[0]),
                ("visual_height_head", actor_critic.visual_height_head),
                (
                    "visual_height_confidence_head",
                    actor_critic.visual_height_confidence_head,
                ),
                (
                    "visual_height_spatial_head",
                    actor_critic.visual_height_spatial_head,
                ),
                (
                    "visual_height_spatial_raster_head",
                    actor_critic.visual_height_spatial_raster_head,
                ),
                (
                    "visual_height_spatial_row_head",
                    actor_critic.visual_height_spatial_row_head,
                ),
                (
                    "visual_height_vertical_decoder",
                    actor_critic.visual_height_vertical_decoder,
                ),
                (
                    "visual_height_profile_head",
                    actor_critic.visual_height_profile_head,
                ),
                (
                    "visual_height_spatial_profile_head",
                    actor_critic.visual_height_spatial_profile_head,
                ),
            ))
        elif train_multi_gap_interval:
            if not hasattr(actor_critic, "visual_gap_multi_interval_head"):
                raise ValueError(
                    "--train_multi_gap_interval requires "
                    "visual_gap_multi_interval_head"
                )
            trainable_modules.append((
                "visual_gap_multi_interval_head",
                actor_critic.visual_gap_multi_interval_head,
            ))
        elif train_gap_perception:
            if not hasattr(actor_critic, "visual_gap_head"):
                raise ValueError(
                    "--train_gap_perception requires visual_gap_head"
                )
            trainable_modules.append(("encoders.0", actor_critic.encoders[0]))
            if getattr(actor_critic, "use_spatial_visual_gap_head", False):
                trainable_modules.append((
                    "visual_gap_spatial_head",
                    actor_critic.visual_gap_spatial_head,
                ))
            else:
                trainable_modules.append((
                    "visual_gap_head", actor_critic.visual_gap_head
                ))
        elif train_ego_motion_head:
            if not hasattr(actor_critic, "ego_motion_head"):
                raise ValueError(
                    "--train_ego_motion_head requires ego_motion_head"
                )
            trainable_modules.append((
                "ego_motion_head",
                actor_critic.ego_motion_head,
            ))
        elif train_base_height_head:
            if not hasattr(actor_critic, "base_height_head"):
                raise ValueError(
                    "--train_base_height_head requires base_height_head"
                )
            trainable_modules.append((
                "base_height_head",
                actor_critic.base_height_head,
            ))
        elif train_terrain_residual:
            if not hasattr(actor_critic, "terrain_depth_residual"):
                raise ValueError(
                    "--train_terrain_residual requires terrain_depth_residual"
                )
            trainable_modules.append((
                "terrain_depth_residual",
                actor_critic.terrain_depth_residual,
            ))
            trainable_modules.append((
                "terrain_detail_encoder",
                actor_critic.terrain_detail_encoder,
            ))
        elif not (
            train_actor_for_terrain
            or train_action_head
            or train_velocity_estimator_adapter
            or train_dynamics_policy
        ):
            trainable_modules.append(("encoders.0", actor_critic.encoders[0]))
        if freeze_teacher_backbone and hasattr(
            actor_critic, "fused_terrain_encoder"
        ):
            multi_gap_module_names = (
                "ego_motion_head",
                "contact_state_head",
                "base_height_head",
                "visual_gap_head",
                "depth_quality_head",
                "dynamic_gate_encoder",
                "reliability_gate",
                "fused_terrain_encoder",
                "terrain_depth_residual",
                "terrain_detail_encoder",
            )
            trainable_modules.extend(
                (name, getattr(actor_critic, name))
                for name in multi_gap_module_names
            )
        if train_velocity_estimator_adapter:
            for module_name in ("memory_s", "state_estimator"):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_velocity_estimator_adapter requires "
                        "actor_critic.{}".format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_student_adapters:
            for module_name in ("memory_a", "memory_s", "state_estimator"):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_student_adapters requires actor_critic.{}"
                        .format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_visual_actor_adapter:
            if not hasattr(actor_critic, "memory_a"):
                raise ValueError(
                    "--train_visual_actor_adapter requires "
                    "actor_critic.memory_a"
                )
            trainable_modules.append(("memory_a", actor_critic.memory_a))
        elif train_visual_policy:
            for module_name in ("memory_a", "actor"):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_visual_policy requires actor_critic.{}"
                        .format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_dynamics_policy:
            # Adapt the complete deployment-safe proprio/control path while
            # preserving the audited visual encoder, TTBE, Gap adapters and
            # critic.  memory_s can infer constant mass/COM/motor effects
            # from proprio history; memory_a and actor can then use that
            # latent to change both takeoffs coherently.
            for module_name in (
                "memory_s", "state_estimator", "memory_a", "actor"
            ):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_dynamics_policy requires actor_critic.{}"
                        .format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_actor_for_terrain:
            for module_name in ("memory_a", "actor"):
                if not hasattr(actor_critic, module_name):
                    raise ValueError(
                        "--train_actor_for_terrain requires actor_critic.{}"
                        .format(module_name)
                    )
                trainable_modules.append(
                    (module_name, getattr(actor_critic, module_name))
                )
        elif train_action_head:
            if not hasattr(actor_critic, "actor"):
                raise ValueError(
                    "--train_action_head requires actor_critic.actor"
                )
            trainable_modules.append(("actor", actor_critic.actor))
        for _, module in trainable_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)

        if train_temporal_belief:
            protected_prefixes = (
                "encoders.0.",
                "memory_s.",
                "state_estimator.",
                "memory_a.",
                "actor.",
                "critic",
                "belief_adapter.",
                "gap1_phase_adapter.",
            )
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and name.startswith(protected_prefixes)
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "TTBE-only mode exposed protected base parameters: {}"
                    .format(accidentally_trainable)
                )
            alpha = getattr(actor_critic, "belief_fusion_alpha", None)
            if alpha is None or float(alpha.item()) != 0.0:
                raise RuntimeError(
                    "TTBE-only P2 requires belief_fusion_alpha == 0"
                )
        if train_temporal_course_residual:
            allowed_prefix = (
                "temporal_gap_geometry_observer.course_residual_heads."
            )
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and not name.startswith(allowed_prefix)
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "Course-residual mode exposed other parameters: {}"
                    .format(accidentally_trainable)
                )
            alpha = getattr(actor_critic, "belief_fusion_alpha", None)
            if alpha is None or float(alpha.item()) != 0.0:
                raise RuntimeError(
                    "Course-residual P2 requires belief_fusion_alpha == 0"
                )
        if train_belief_residual_control:
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and not name.startswith("belief_adapter.")
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "P3 residual-control mode exposed non-adapter parameters: {}"
                    .format(accidentally_trainable)
                )
            alpha = float(actor_critic.belief_fusion_alpha.item())
            # alpha is stored in a float32 buffer; exact CLI 0.05 reloads as
            # 0.05000000074505806 and must not fail its own admitted bound.
            if not 0.0 < alpha <= 0.05 + 1.0e-7:
                raise RuntimeError(
                    "P3 residual-control alpha is outside (0, 0.05]: {}"
                    .format(alpha)
                )
        if train_gap1_phase_residual_control:
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and not name.startswith("gap1_phase_adapter.")
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "Gap1 phase residual mode exposed non-local parameters: "
                    "{}".format(accidentally_trainable)
                )
            alpha = float(actor_critic.belief_fusion_alpha.item())
            local_alpha = float(
                actor_critic.gap1_phase_adapter_alpha.item()
            )
            if not 0.0 < alpha <= 0.05 + 1.0e-7:
                raise RuntimeError(
                    "Gap1 phase residual global alpha is outside "
                    "(0, 0.05]: {}".format(alpha)
                )
            if local_alpha != 1.0:
                raise RuntimeError(
                    "Gap1 phase adapter must be explicitly enabled"
                )
        if train_dynamics_belief_control:
            allowed_dynamics_prefixes = (
                "dynamics_memory.",
                "dynamics_belief_head.",
                "dynamics_belief_adapter.",
            )
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and not name.startswith(allowed_dynamics_prefixes)
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "Dynamics-belief mode exposed base-policy parameters: {}"
                    .format(accidentally_trainable)
                )
            dynamics_alpha = float(
                actor_critic.dynamics_fusion_alpha.item()
            )
            if not 0.0 < dynamics_alpha <= 1.0:
                raise RuntimeError(
                    "Dynamics-belief alpha is outside (0, 1]: {}"
                    .format(dynamics_alpha)
                )
        if train_compact_reward_critic:
            allowed_critic_prefixes = (
                "critic_encoders.",
                "memory_c.",
                "critic.",
            )
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
                and not name.startswith(allowed_critic_prefixes)
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "Compact reward critic mode exposed action-path "
                    "parameters: {}".format(accidentally_trainable)
                )
        if train_compact_reward_action_head:
            accidentally_trainable = [
                name for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad and not name.startswith("actor.")
            ]
            if accidentally_trainable:
                raise RuntimeError(
                    "Compact reward action-head mode exposed non-actor "
                    "parameters: {}".format(accidentally_trainable)
                )

        trainable_parameters = [
            parameter
            for parameter in actor_critic.parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("No trainable student parameters found")

        old_optimizer = ppo_runner.alg.optimizer
        optimizer_defaults = dict(old_optimizer.defaults)
        effective_learning_rate = (
            float(learning_rate)
            if learning_rate is not None
            else float(train_cfg.algorithm.learning_rate)
        )
        optimizer_defaults["lr"] = effective_learning_rate
        ppo_runner.alg.optimizer = type(old_optimizer)(
            trainable_parameters,
            **optimizer_defaults,
        )
        ppo_runner.alg.learning_rate = effective_learning_rate
        if hasattr(ppo_runner.alg, "lr_scheduler"):
            raise ValueError(
                "Selective student training does not support an active LR scheduler"
            )

        total_parameters = sum(
            parameter.numel() for parameter in actor_critic.parameters()
        )
        trainable_count = sum(
            parameter.numel() for parameter in trainable_parameters
        )
        module_names = ", ".join(name for name, _ in trainable_modules)
        trainable_audit = {
            "selective_modules": [name for name, _ in trainable_modules],
            "trainable_parameter_count": trainable_count,
            "total_parameter_count": total_parameters,
            "trainable_fraction": trainable_count / total_parameters,
            "trainable_parameters": [
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "numel": parameter.numel(),
                }
                for name, parameter in actor_critic.named_parameters()
                if parameter.requires_grad
            ],
            "belief_fusion_alpha": (
                float(actor_critic.belief_fusion_alpha.item())
                if hasattr(actor_critic, "belief_fusion_alpha") else None
            ),
            "belief_target_course_index": getattr(
                actor_critic, "belief_target_course_index", None
            ),
            "belief_residual_near_x_cutoff": getattr(
                actor_critic, "belief_residual_near_x_cutoff", None
            ),
            "gap1_phase_adapter_alpha": (
                float(actor_critic.gap1_phase_adapter_alpha.item())
                if hasattr(actor_critic, "gap1_phase_adapter_alpha")
                else None
            ),
            "gap1_phase_residual_scale": (
                float(actor_critic.gap1_phase_residual_scale.item())
                if hasattr(actor_critic, "gap1_phase_residual_scale")
                else None
            ),
            "gap1_phase_near_x_start": getattr(
                actor_critic, "gap1_phase_near_x_start", None
            ),
            "gap1_phase_far_x_end": getattr(
                actor_critic, "gap1_phase_far_x_end", None
            ),
            "gap1_phase_gate_temperature": getattr(
                actor_critic, "gap1_phase_gate_temperature", None
            ),
            "gap1_phase_uses_proprio_history": bool(getattr(
                actor_critic, "gap1_phase_uses_proprio_history", False
            )),
            "gap1_phase_adapter_input_size": (
                int(actor_critic.gap1_phase_adapter.model[0].in_features)
                if hasattr(actor_critic, "gap1_phase_adapter") else None
            ),
            "gap1_action_delta_loss_coef": float(getattr(
                ppo_runner.alg, "gap1_action_delta_loss_coef", 0.0
            )),
            "gap1_action_delta_beta": float(getattr(
                ppo_runner.alg, "gap1_action_delta_beta", 0.0
            )),
            "gap1_action_delta_offphase_only": bool(getattr(
                ppo_runner.alg, "gap1_action_delta_offphase_only", False
            )),
            "gap1_teacher_action_loss_coef": float(getattr(
                ppo_runner.alg, "gap1_teacher_action_loss_coef", 0.0
            )),
            "action_anchor_loss_coef": float(getattr(
                ppo_runner.alg, "action_anchor_loss_coef", 0.0
            )),
            "action_anchor_beta": float(getattr(
                ppo_runner.alg, "action_anchor_beta", 0.0
            )),
            "action_anchor_critical_scale": float(getattr(
                ppo_runner.alg, "action_anchor_critical_scale", 1.0
            )),
            "action_anchor_source_checkpoint": getattr(
                ppo_runner.alg, "action_anchor_source_checkpoint", None
            ),
            "critical_action_loss_weight": float(getattr(
                ppo_runner.alg, "critical_action_loss_weight", 1.0
            )),
            "critical_gap_near_min": float(getattr(
                ppo_runner.alg, "critical_gap_near_min", -0.5
            )),
            "critical_gap_near_max": float(getattr(
                ppo_runner.alg, "critical_gap_near_max", 1.5
            )),
            "gap1_teacher_only": gap1_teacher_only,
            "dynamics_fusion_alpha": (
                float(actor_critic.dynamics_fusion_alpha.item())
                if hasattr(actor_critic, "dynamics_fusion_alpha") else None
            ),
            "dynamics_residual_scale": (
                float(actor_critic.dynamics_residual_scale.item())
                if hasattr(actor_critic, "dynamics_residual_scale") else None
            ),
            "dynamics_belief_loss_coef": float(getattr(
                ppo_runner.alg, "dynamics_belief_loss_coef", 0.0
            )),
            "dynamics_belief_warmup_steps": int(getattr(
                ppo_runner.alg, "dynamics_belief_warmup_steps", 0
            )),
        }
        with open(
            os.path.join(ppo_runner.log_dir, "trainable_parameters.json"),
            "w",
        ) as stream:
            json.dump(trainable_audit, stream, indent=2)
        print(
            "Selective student training: {} "
            "({}/{} parameters, {:.2f}%).".format(
                module_names,
                trainable_count,
                total_parameters,
                100.0 * trainable_count / total_parameters,
            )
        )
    if learning_rate is not None:
        # A resumed optimizer carries the checkpoint's old learning rate.
        # Re-apply an explicit override after loading its state.
        ppo_runner.alg.learning_rate = learning_rate
        for param_group in ppo_runner.alg.optimizer.param_groups:
            param_group["lr"] = learning_rate

    # --- wandb: explicit config injection into runner ---
    wandb_cfg = {
        "enable": train_cfg.wandb.enable,
        "entity": train_cfg.wandb.entity,
        "project": train_cfg.wandb.project,
        "name": train_cfg.wandb.name or os.path.basename(ppo_runner.log_dir),
    }
    ppo_runner.wandb_cfg = wandb_cfg  # force-override, bypass class_to_dict

    if wandb_cfg["enable"] and wandb.run is None:
        print(f"[WandB] Initializing run: entity={wandb_cfg['entity']}, project={wandb_cfg['project']}, name={wandb_cfg['name']}")
        wandb.init(
            entity=wandb_cfg["entity"],
            project=wandb_cfg["project"],
            name=wandb_cfg["name"],
            dir=ppo_runner.log_dir,
            sync_tensorboard=False,
        )

    ppo_runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations,
        # Random episode counters are useful for stationary PPO rollouts, but
        # they break the camera-frame clock and recurrent terrain lifecycle at
        # the start of online DAgger and TTBE residual control. Begin those
        # recurrent, frame-sensitive runs at a real reset.
        init_at_random_ep_len=not (
            getattr(args, "online_dagger", False)
            or getattr(args, "train_belief_residual_control", False)
            or getattr(args, "train_gap1_phase_residual_control", False)
            or getattr(args, "train_compact_reward_critic", False)
            or getattr(args, "train_compact_reward_action_head", False)
            or getattr(args, "train_dynamics_policy", False)
            or getattr(args, "train_dynamics_belief_control", False)
            or getattr(args, "safe_control_ppo", False)
            or bool(getattr(
                train_cfg.runner, "start_at_episode_reset", False
            ))
        ),
    )

    if wandb.run is not None:
        wandb.finish()

if __name__ == '__main__':
    args = get_args([
        {
            "name": "--checkpoint_path",
            "type": str,
            "default": None,
            "help": (
                "Load this exact checkpoint filename before selective "
                "training; supports named stage files and skips optimizer state."
            ),
        },
        {
            "name": "--initialize_reactive_checkpoint",
            "type": str,
            "default": None,
            "help": (
                "Initialize a TTBE policy from the exact T3 reactive "
                "checkpoint. Copies only the depth/estimator/actor control "
                "path, initializes new TTBE modules separately, forces "
                "belief alpha to zero and writes a migration audit."
            ),
        },
        {
            "name": "--disable_ckpt_manipulator",
            "action": "store_true",
            "default": False,
            "help": (
                "Preserve an existing student visual encoder when resuming "
                "student-to-student training."
            ),
        },
        {
            "name": "--freeze_teacher_backbone",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the teacher-derived estimator, recurrent actor and "
                "action head after loading; train the actor encoder and, for "
                "MultiGapStudentPolicy, all terrain perception/fusion heads. "
                "Use for a fresh teacher-to-depth-student distillation run."
            ),
        },
        {
            "name": "--initialize_teacher_backbone",
            "action": "store_true",
            "default": False,
            "help": (
                "After loading a student checkpoint, replace its actor GRU, "
                "action MLP, estimator GRU and velocity estimator with the "
                "compatible weights from the configured teacher."
            ),
        },
        {
            "name": "--train_student_adapters",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the final teacher action MLP and all critic modules; "
                "train actor encoders.0, actor GRU, estimator GRU and state "
                "estimator to adapt delayed deployable observations."
            ),
        },
        {
            "name": "--train_velocity_estimator_adapter",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze depth, actor GRU, action MLP and all TTBE modules; "
                "train only memory_s and state_estimator for proprioceptive "
                "linear-velocity adaptation."
            ),
        },
        {
            "name": "--train_visual_actor_adapter",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the velocity estimator, final action MLP and critic; "
                "train only actor encoders.0 and the actor GRU."
            ),
        },
        {
            "name": "--train_visual_policy",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the velocity estimator and critic; train the visual "
                "encoder, actor GRU and final actor MLP end to end."
            ),
        },
        {
            "name": "--train_dynamics_policy",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze vision, TTBE, Gap residuals and critic; train the "
                "proprio estimator GRU/head plus actor GRU/action MLP for "
                "deployment-safe dynamics adaptation."
            ),
        },
        {
            "name": "--train_terrain_residual",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete student and train only the zero-initialized "
                "depth-to-teacher-terrain latent residual bridge."
            ),
        },
        {
            "name": "--train_base_height_head",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete student except the proprioceptive "
                "base-height estimator used by the analytic terrain bridge."
            ),
        },
        {
            "name": "--train_ego_motion_head",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete student except the supervised ego-motion "
                "mean and uncertainty head."
            ),
        },
        {
            "name": "--train_gap_perception",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete student except the depth encoder and "
                "distance-ordered local Gap geometry/confidence head."
            ),
        },
        {
            "name": "--train_multi_gap_interval",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze actor, shared depth encoder and all other modules; "
                "train only the capture-aligned multi-candidate Gap head."
            ),
        },
        {
            "name": "--train_temporal_belief",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze model_25000, the depth encoder and the alpha-zero "
                "belief adapter; train only deployable TTBE perception, "
                "ego/contact/height/quality and reliability modules."
            ),
        },
        {
            "name": "--train_temporal_course_residual",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete policy except zero-initialized, "
                "physical-course-specific temporal geometry corrections."
            ),
        },
        {
            "name": "--freeze_temporal_ego_motion",
            "action": "store_true",
            "default": False,
            "help": (
                "With --train_temporal_belief, keep an already validated "
                "ego_motion_head frozen while continuing the visual, "
                "temporal, contact, height, quality and reliability modules."
            ),
        },
        {
            "name": "--train_belief_residual_control",
            "action": "store_true",
            "default": False,
            "help": (
                "P3 outcome-driven PPO: freeze the complete policy and train "
                "only belief_adapter with the compact-task environment reward."
            ),
        },
        {
            "name": "--train_gap1_phase_residual_control",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze T4, the admitted Gap2 adapter and the complete base "
                "action path; train only the zero-initialized Gap1 "
                "approach/landing phase adapter with compact-task PPO."
            ),
        },
        {
            "name": "--train_dynamics_belief_control",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the admitted visual/TTBE/base action path and train "
                "only the independent proprio-history GRU, explicit "
                "robot-dynamics belief head and bounded action adapter."
            ),
        },
        {
            "name": "--train_compact_reward_critic",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete deployable Student action path and "
                "adapt only critic encoders, critic GRU and critic MLP to "
                "the strict compact-course outcome reward."
            ),
        },
        {
            "name": "--train_compact_reward_action_head",
            "action": "store_true",
            "default": False,
            "help": (
                "Load a compact-reward critic checkpoint, freeze the critic "
                "and complete perception/recurrent path, and train only the "
                "final action MLP with anchored compact-task PPO."
            ),
        },
        {
            "name": "--belief_fusion_alpha",
            "type": float,
            "default": None,
            "help": (
                "Internal P3 latent residual alpha; residual-control mode "
                "requires a value in (0, 0.05]."
            ),
        },
        {
            "name": "--dynamics_fusion_alpha",
            "type": float,
            "default": None,
            "help": (
                "Dynamics-belief residual blend in (0, 1]; the separate "
                "residual scale bounds its final actor-latent authority."
            ),
        },
        {
            "name": "--dynamics_residual_scale",
            "type": float,
            "default": None,
            "help": (
                "Maximum dynamics-belief actor-latent residual scale in "
                "(0, 1]; default comes from the task config."
            ),
        },
        {
            "name": "--belief_target_course_index",
            "type": int,
            "default": None,
            "help": (
                "Override the immutable course slot whose reliable belief "
                "may drive belief_adapter. Use 0 for a controlled Gap1 "
                "residual experiment and 1 for the admitted Gap2 path."
            ),
        },
        {
            "name": "--belief_residual_near_x_cutoff",
            "type": float,
            "default": None,
            "help": (
                "Override the near-edge distance where the belief residual "
                "starts fading out before takeoff."
            ),
        },
        {
            "name": "--gap1_phase_near_x_start",
            "type": float,
            "default": None,
            "help": (
                "Gap1 believed near-edge distance where the local residual "
                "smoothly opens during final approach."
            ),
        },
        {
            "name": "--gap1_phase_residual_scale",
            "type": float,
            "default": None,
            "help": (
                "Independent Gap1 latent-residual scale in [0, 1]; the "
                "legacy-equivalent value is 0.05."
            ),
        },
        {
            "name": "--gap1_phase_far_x_end",
            "type": float,
            "default": None,
            "help": (
                "Gap1 believed far-edge distance where the local residual "
                "closes after crossing and immediate landing."
            ),
        },
        {
            "name": "--gap1_phase_gate_temperature",
            "type": float,
            "default": None,
            "help": "Temperature of both smooth Gap1 phase gate edges.",
        },
        {
            "name": "--temporal_gap_confidence_threshold",
            "type": float,
            "default": None,
            "help": "Override the temporal Gap observer admission threshold.",
        },
        {
            "name": "--regular_gap_prior",
            "action": "store_true",
            "default": False,
            "help": (
                "Enable deployment-safe fixed-spacing downstream Gap priors "
                "during rollout/training."
            ),
        },
        {
            "name": "--train_visual_height_bridge",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze the complete student except the depth encoder and "
                "capture-aligned 21x11 teacher-height prediction head."
            ),
        },
        {
            "name": "--train_actor_for_terrain",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze perception, estimators and critic; adapt only the "
                "actor GRU and final action MLP to the fused terrain input."
            ),
        },
        {
            "name": "--train_action_head",
            "action": "store_true",
            "default": False,
            "help": (
                "Freeze perception, estimators, recurrent state and critic; "
                "adapt only the final actor MLP on DAgger action labels."
            ),
        },
        {
            "name": "--safe_control_ppo",
            "action": "store_true",
            "default": False,
            "help": (
                "With --train_action_head or --train_actor_for_terrain, use "
                "online outcome/safety PPO instead of offline distillation."
            ),
        },
        {
            "name": "--safe_dof_vel_limit_penalty",
            "type": float,
            "default": -2.0,
            "help": (
                "Negative online PPO reward scale for joint velocity-limit "
                "excursions in --safe_control_ppo mode."
            ),
        },
        *[
            {
                "name": "--disable_{}_randomization".format(axis),
                "action": "store_true",
                "default": False,
                "help": (
                    "Dynamics curriculum: disable only {} randomization; "
                    "final acceptance must omit this flag."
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
            "name": "--com_randomization_scale",
            "type": float,
            "default": None,
            "help": (
                "Curriculum multiplier for every COM randomization bound. "
                "Use 0 < scale <= 1; final acceptance must use 1."
            ),
        },
        {
            "name": "--offline_dataset_only",
            "action": "store_true",
            "default": False,
            "help": (
                "For pure TwoStageRunner pretraining, read observation "
                "dimensions from dataset metadata and skip Isaac Gym, PhysX "
                "and camera creation."
            ),
        },
        {
            "name": "--online_dagger",
            "action": "store_true",
            "default": False,
            "help": (
                "Skip offline pretraining and distill teacher actions on "
                "states reached by the simulator policy."
            ),
        },
        {
            "name": "--teacher_act_prob",
            "type": float,
            "default": None,
            "help": (
                "Probability that the teacher action controls each online "
                "episode; zero is pure student-state DAgger."
            ),
        },
        {
            "name": "--teacher_checkpoint_path",
            "type": str,
            "default": None,
            "help": (
                "Override the privileged teacher checkpoint used for "
                "distillation and teacher-backbone initialization."
            ),
        },
        {
            "name": "--dataset_dir",
            "action": "append",
            "default": None,
            "help": (
                "Override pretrain_dataset.data_dir. Repeat to combine the "
                "teacher dataset with one or more DAgger datasets."
            ),
        },
        {
            "name": "--keep_latest_n_trajs",
            "type": int,
            "default": None,
            "help": (
                "Override the dataset trajectory cap; use 0 to load every "
                "trajectory found under --dataset_dir."
            ),
        },
        {
            "name": "--start_at_trajectory_beginning",
            "action": "store_true",
            "default": False,
            "help": (
                "Start every sampled recurrent sequence at frame zero so its "
                "GRU hidden state matches the recorded episode history."
            ),
        },
        {
            "name": "--distill_target",
            "type": str,
            "default": None,
            "help": (
                "Override the action distillation loss target, for example "
                "l1 or mse_sum."
            ),
        },
        {
            "name": "--num_mini_batches",
            "type": int,
            "default": None,
            "help": (
                "Override algorithm.num_mini_batches. Recurrent offline "
                "training should normally use no more mini-batches than "
                "parallel environments."
            ),
        },
        {
            "name": "--learning_rate",
            "type": float,
            "default": None,
            "help": (
                "Override the optimizer learning rate, including after "
                "resuming an optimizer checkpoint."
            ),
        },
        {
            "name": "--save_interval",
            "type": int,
            "default": None,
            "help": "Override runner.save_interval for staged checkpoints.",
        },
        {
            "name": "--distillation_loss_coef",
            "type": float,
            "default": None,
            "help": "Override the final-action behavior-cloning loss weight.",
        },
        {
            "name": "--critical_action_loss_weight",
            "type": float,
            "default": None,
            "help": (
                "Weight action imitation near a future Gap or during "
                "airborne/landing phases; values must be >= 1."
            ),
        },
        {
            "name": "--critical_gap_near_min",
            "type": float,
            "default": None,
            "help": "Near-edge lower bound for phase-aware action losses.",
        },
        {
            "name": "--critical_gap_near_max",
            "type": float,
            "default": None,
            "help": "Near-edge upper bound for phase-aware action losses.",
        },
        {
            "name": "--action_anchor_loss_coef",
            "type": float,
            "default": None,
            "help": (
                "Smooth-L1 trust-region weight toward the exact student "
                "loaded by --checkpoint_path; zero disables anchoring."
            ),
        },
        {
            "name": "--action_anchor_beta",
            "type": float,
            "default": None,
            "help": "Smooth-L1 beta for frozen-reference action anchoring.",
        },
        {
            "name": "--action_anchor_critical_scale",
            "type": float,
            "default": None,
            "help": (
                "Anchor multiplier in Gap/airborne critical phases; zero "
                "leaves those frames free for weighted teacher correction."
            ),
        },
        {
            "name": "--gap1_action_delta_loss_coef",
            "type": float,
            "default": None,
            "help": (
                "Regularize the Gap1-local policy toward the same frozen "
                "policy with only that local adapter disabled."
            ),
        },
        {
            "name": "--gap1_action_delta_offphase_only",
            "action": "store_true",
            "default": False,
            "help": (
                "Apply the exact-base action regularizer only outside the "
                "simulator-labeled physical Gap1 phase."
            ),
        },
        {
            "name": "--gap1_teacher_action_loss_coef",
            "type": float,
            "default": None,
            "help": (
                "Imitate the privileged teacher only in the simulator-labeled "
                "physical Gap1 window; labels are training-only and "
                "deployment remains oracle-free."
            ),
        },
        {
            "name": "--gap1_teacher_only",
            "action": "store_true",
            "default": False,
            "help": (
                "Disable sparse PPO loss in the selective Gap1 stage and "
                "train from physical-Gap1 teacher imitation plus any action "
                "regularizer."
            ),
        },
        {
            "name": "--dynamics_belief_loss_coef",
            "type": float,
            "default": None,
            "help": (
                "Weight for normalized friction/COM/mass/motor belief "
                "supervision; dynamics-belief mode defaults zero to one."
            ),
        },
        {
            "name": "--dynamics_belief_loss_beta",
            "type": float,
            "default": None,
            "help": "Smooth-L1 beta for normalized dynamics belief.",
        },
        {
            "name": "--dynamics_belief_warmup_steps",
            "type": int,
            "default": None,
            "help": (
                "Ignore dynamics labels before this many episode control "
                "steps, when the hidden dynamics are not yet observable."
            ),
        },
        {
            "name": "--distill_latent_coef",
            "type": float,
            "default": None,
            "help": "Override the visual-to-teacher latent matching loss weight.",
        },
        {
            "name": "--terrain_latent_loss_coef",
            "type": float,
            "default": None,
            "help": (
                "Override the MultiGap fused-terrain to teacher-height-latent "
                "alignment loss coefficient."
            ),
        },
        {
            "name": "--terrain_teacher_forcing_prob",
            "type": float,
            "default": None,
            "help": (
                "Probability of feeding GT future Gap geometry to the fused "
                "terrain encoder during each offline training step."
            ),
        },
        {
            "name": "--base_height_loss_coef",
            "type": float,
            "default": None,
            "help": "Override the supervised base-height loss coefficient.",
        },
        {
            "name": "--ego_motion_loss_coef",
            "type": float,
            "default": None,
            "help": "Override the supervised ego-motion mean loss coefficient.",
        },
        {
            "name": "--motion_uncertainty_loss_coef",
            "type": float,
            "default": None,
            "help": "Override the ego-motion Gaussian NLL coefficient.",
        },
        {
            "name": "--visual_gap_label_min_x",
            "type": float,
            "default": None,
            "help": (
                "Minimum capture-time near-edge distance supervised as a "
                "current visual interval; passed geometry belongs to memory."
            ),
        },
        {
            "name": "--visual_gap_label_max_x",
            "type": float,
            "default": None,
            "help": (
                "Maximum capture-time near-edge distance supervised as a "
                "resolvable current visual interval."
            ),
        },
        *[
            {
                "name": "--" + name,
                "type": float,
                "default": None,
                "help": "Override algorithm.{} for staged training.".format(name),
            }
            for name in (
                "gap_visual_loss_coef",
                "gap_visibility_loss_coef",
                "gap_memory_loss_coef",
                "gap_fused_loss_coef",
                "gap_takeoff_loss_coef",
                "gap_takeoff_tail_loss_coef",
                "gap_takeoff_event_tail_loss_coef",
                "gap_course_order_loss_coef",
                "reliability_gate_loss_coef",
                "depth_quality_loss_coef",
                "depth_frame_loss_coef",
                "visual_height_loss_coef",
                "visual_height_positive_weight",
            )
        ],
        {
            "name": "--gap_takeoff_tail_fraction",
            "type": float,
            "default": None,
            "help": (
                "Upper-tail fraction optimized independently for every "
                "physical Gap and near/far edge."
            ),
        },
        {
            "name": "--gap_takeoff_gap1_weight",
            "type": float,
            "default": None,
            "help": (
                "Relative upper-tail weight for physical Gap1; other Gap "
                "groups retain weight 1."
            ),
        },
        {
            "name": "--gap_course_order_margin",
            "type": float,
            "default": None,
            "help": (
                "Minimum predicted platform between an earlier Gap far edge "
                "and the next Gap near edge."
            ),
        },
        {
            "name": "--num_learning_epochs",
            "type": int,
            "default": None,
            "help": (
                "Override algorithm.num_learning_epochs. Small recurrent "
                "DAgger datasets should normally start with 1-2 epochs per "
                "iteration to limit repeated fitting of the same sequence."
            ),
        },
    ])
    train(args)
