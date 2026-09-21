#!/usr/bin/env python3
"""Export a distilled Go2 Leap depth policy as a self-contained TorchScript model.

The exported module owns the depth CNN, linear-velocity estimator GRU, actor
GRU, and actor MLP.  Its public interface is:

    action = model(observation)  # observation: (3120,), action: (12,)
    model.reset()                # call at every episode/reset

The adjacent ``*.metadata.json`` file is part of the export.  It records the
exact observation layout, normalization, camera, and low-level control
parameters needed by MuJoCo and the real-robot runtime.
"""

import argparse
import copy
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

import rsl_rl.modules as modules


def _normalize_numpy_attributes(module: nn.Module) -> None:
    """Convert NumPy scalar module attributes rejected by TorchScript."""
    for submodule in module.modules():
        for name, value in list(submodule.__dict__.items()):
            if isinstance(value, np.integer):
                setattr(submodule, name, int(value))
            elif isinstance(value, np.floating):
                setattr(submodule, name, float(value))


class LeapStudentPolicy(nn.Module):
    """Single-robot inference graph for EncoderStateAcRecurrent."""

    def __init__(
        self,
        actor_critic: nn.Module,
        observation_dim: int,
        depth_slice: Tuple[int, int],
        depth_shape: Sequence[int],
        estimator_indices: Sequence[int],
        estimator_target_indices: Sequence[int],
    ):
        super().__init__()
        if len(depth_shape) != 3:
            raise ValueError("forward_depth must have shape (C, H, W)")
        if len(actor_critic.encoders) != 1:
            raise ValueError("Leap export currently requires exactly one depth encoder")
        if actor_critic.memory_s.rnn.__class__ is not nn.GRU:
            raise TypeError("Leap export currently supports a GRU state estimator")
        if actor_critic.memory_a.rnn.__class__ is not nn.GRU:
            raise TypeError("Leap export currently supports a GRU actor")

        self.observation_dim = int(observation_dim)
        self.depth_start = int(depth_slice[0])
        self.depth_stop = int(depth_slice[1])
        self.depth_channels = int(depth_shape[0])
        self.depth_height = int(depth_shape[1])
        self.depth_width = int(depth_shape[2])

        self.depth_encoder = copy.deepcopy(actor_critic.encoders[0])
        self.estimator_gru = copy.deepcopy(actor_critic.memory_s.rnn)
        self.state_estimator = copy.deepcopy(actor_critic.state_estimator)
        self.actor_gru = copy.deepcopy(actor_critic.memory_a.rnn)
        self.actor = copy.deepcopy(actor_critic.actor)
        _normalize_numpy_attributes(self)

        self.register_buffer(
            "estimator_indices",
            torch.tensor(list(estimator_indices), dtype=torch.long),
        )
        self.register_buffer(
            "estimator_target_indices",
            torch.tensor(list(estimator_target_indices), dtype=torch.long),
        )
        self.register_buffer(
            "estimator_hidden",
            torch.zeros(
                self.estimator_gru.num_layers,
                1,
                self.estimator_gru.hidden_size,
            ),
        )
        self.register_buffer(
            "actor_hidden",
            torch.zeros(
                self.actor_gru.num_layers,
                1,
                self.actor_gru.hidden_size,
            ),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        obs = observation.reshape(1, self.observation_dim)

        estimator_input = torch.index_select(obs, 1, self.estimator_indices)
        estimator_output, estimator_hidden = self.estimator_gru(
            estimator_input.unsqueeze(0),
            self.estimator_hidden,
        )
        self.estimator_hidden.copy_(estimator_hidden)
        estimated_state = self.state_estimator(estimator_output.squeeze(0))

        actor_obs = obs.clone()
        actor_obs.index_copy_(
            1,
            self.estimator_target_indices,
            estimated_state,
        )

        depth = actor_obs[
            :,
            self.depth_start:self.depth_stop,
        ].reshape(
            1,
            self.depth_channels,
            self.depth_height,
            self.depth_width,
        )
        depth_latent = self.depth_encoder(depth)
        embedded_obs = torch.cat(
            (
                actor_obs[:, :self.depth_start],
                depth_latent,
                actor_obs[:, self.depth_stop:],
            ),
            dim=1,
        )

        actor_output, actor_hidden = self.actor_gru(
            embedded_obs.unsqueeze(0),
            self.actor_hidden,
        )
        self.actor_hidden.copy_(actor_hidden)
        return self.actor(actor_output.squeeze(0)).squeeze(0)

    @torch.jit.export
    def reset(self) -> None:
        self.estimator_hidden.zero_()
        self.actor_hidden.zero_()


def _component_layout(
    obs_segments: Mapping[str, Sequence[int]],
) -> Tuple[Dict[str, Tuple[int, int]], int]:
    layout = {}
    offset = 0
    for name, shape in obs_segments.items():
        size = int(np.prod(shape))
        layout[name] = (offset, offset + size)
        offset += size
    return layout, offset


def _indices_for_components(
    layout: Mapping[str, Tuple[int, int]],
    component_names: Iterable[str],
) -> List[int]:
    indices = []
    for name in component_names:
        if name not in layout:
            raise KeyError("Observation component {!r} is missing".format(name))
        start, stop = layout[name]
        indices.extend(range(start, stop))
    return indices


def _find_dataset_metadata(data_dir: str) -> Path:
    data_dir = Path(data_dir).expanduser().resolve()
    direct = data_dir / "metadata.json"
    if direct.is_file():
        return direct
    candidates = sorted(data_dir.rglob("metadata.json"))
    if not candidates:
        raise FileNotFoundError(
            "Dataset metadata required below {}".format(data_dir)
        )
    return candidates[0]


def _load_dataset_metadata(config: Mapping) -> Mapping:
    data_dirs = config["runner"]["pretrain_dataset"]["data_dir"]
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]
    elif not isinstance(data_dirs, (list, tuple)) or not data_dirs:
        raise ValueError("pretrain_dataset.data_dir must not be empty")

    reference = None
    reference_path = None
    for data_dir in dict.fromkeys(data_dirs):
        metadata_path = _find_dataset_metadata(data_dir)
        with metadata_path.open("r") as f:
            metadata = json.load(f, object_pairs_hook=OrderedDict)
        if reference is None:
            reference = metadata
            reference_path = metadata_path
            continue
        for key in ("obs_segments", "obs_disassemble_mapping"):
            if metadata.get(key) != reference.get(key):
                raise ValueError(
                    "Dataset metadata key {!r} differs between {} and {}".format(
                        key,
                        reference_path,
                        metadata_path,
                    )
                )
    return reference


def _build_actor_critic(config: Mapping, dataset_metadata: Mapping) -> nn.Module:
    policy_cfg = copy.deepcopy(config["policy"])
    obs_segments = OrderedDict(dataset_metadata["obs_segments"])
    privileged_segments = OrderedDict(
        config["algorithm"]["teacher_policy"]["obs_segments"]
    )
    _, num_actor_obs = _component_layout(obs_segments)
    _, num_critic_obs = _component_layout(privileged_segments)

    policy_cfg.update(
        num_actor_obs=num_actor_obs,
        num_critic_obs=num_critic_obs,
        num_actions=int(config["env"]["num_actions"]),
        obs_segments=obs_segments,
        privileged_obs_segments=privileged_segments,
    )
    policy_class_name = config["runner"]["policy_class_name"]
    try:
        policy_class = getattr(modules, policy_class_name)
    except AttributeError as exc:
        raise ValueError(
            "Unknown policy class {!r}".format(policy_class_name)
        ) from exc
    return policy_class(**policy_cfg)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _default_output(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(
        checkpoint_path.stem + "_leap_student_jit.pt"
    )


def _export_metadata(
    config: Mapping,
    dataset_metadata: Mapping,
    checkpoint_path: Path,
    checkpoint_iteration: int,
    output_path: Path,
    observation_dim: int,
) -> Mapping:
    return {
        "format_version": 1,
        "policy_kind": "go2_leap_depth_student",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_iteration": int(checkpoint_iteration),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "torchscript": str(output_path.resolve()),
        "interface": {
            "input_name": "observation",
            "input_shape": [observation_dim],
            "input_dtype": "float32",
            "output_name": "action",
            "output_shape": [int(config["env"]["num_actions"])],
            "output_dtype": "float32",
            "reset_method": "reset",
        },
        "observation": {
            "segments": dataset_metadata["obs_segments"],
            "scales": config["normalization"]["obs_scales"],
            "clip": config["normalization"]["clip_observations"],
            "lin_vel_input": "zeros; replaced inside the policy by the estimator",
            "depth_preprocessing": {
                "source_units": "meters",
                "clip_range_m": config["sensor"]["forward_camera"]["depth_range"],
                "normalize_to": [0.0, 1.0],
                "crop_top_bottom": config["sensor"]["forward_camera"][
                    "crop_top_bottom"
                ],
                "crop_left_right": config["sensor"]["forward_camera"][
                    "crop_left_right"
                ],
                "resize_hw": config["sensor"]["forward_camera"][
                    "output_resolution"
                ],
                "training_interpolation": "bicubic",
            },
        },
        "camera": config["sensor"]["forward_camera"],
        "sensors": config["sensor"],
        "control": {
            "sim_dt_s": config["sim"]["dt"],
            "decimation": config["control"]["decimation"],
            "control_dt_s": (
                config["sim"]["dt"] * config["control"]["decimation"]
            ),
            "control_type": config["control"]["control_type"],
            "action_scale": config["control"]["action_scale"],
            "stiffness": config["control"]["stiffness"],
            "damping": config["control"]["damping"],
            "default_joint_angles": config["init_state"][
                "default_joint_angles"
            ],
            "clip_actions": config["normalization"]["clip_actions"],
        },
        "initial_state": config["init_state"],
        "commands": config["commands"],
        "notes": [
            "The input observation must already be scaled and clipped.",
            "Call reset() whenever the simulator or robot episode resets.",
            "Keep the training joint order when building observations and applying actions.",
            "Depth refresh and latency must be reproduced by the target runtime.",
        ],
    }


def export_policy(
    checkpoint_path: Path,
    config_path: Path,
    output_path: Path,
) -> Tuple[Path, Path]:
    with config_path.open("r") as f:
        config = json.load(f, object_pairs_hook=OrderedDict)
    dataset_metadata = _load_dataset_metadata(config)
    actor_critic = _build_actor_critic(config, dataset_metadata)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
    actor_critic.eval()

    obs_segments = OrderedDict(dataset_metadata["obs_segments"])
    layout, observation_dim = _component_layout(obs_segments)
    if config["policy"]["encoder_component_names"] != ["forward_depth"]:
        raise ValueError("Expected forward_depth to be the only actor encoder")
    depth_start, depth_stop = layout["forward_depth"]
    depth_shape = obs_segments["forward_depth"]
    estimator_indices = _indices_for_components(
        layout,
        config["policy"]["estimator_obs_components"],
    )
    target_indices = _indices_for_components(
        layout,
        config["policy"]["estimator_target_components"],
    )

    wrapper = LeapStudentPolicy(
        actor_critic=actor_critic,
        observation_dim=observation_dim,
        depth_slice=(depth_start, depth_stop),
        depth_shape=depth_shape,
        estimator_indices=estimator_indices,
        estimator_target_indices=target_indices,
    ).eval()

    torch.manual_seed(1)
    observations = torch.randn(8, observation_dim)
    observations[:, depth_start:depth_stop] = torch.rand(
        8,
        depth_stop - depth_start,
    )

    actor_critic.reset()
    wrapper.reset()
    native_actions = []
    wrapper_actions = []
    with torch.no_grad():
        for obs in observations:
            native_actions.append(actor_critic.act_inference(obs.unsqueeze(0))[0])
            wrapper_actions.append(wrapper(obs))
    native_actions = torch.stack(native_actions)
    wrapper_actions = torch.stack(wrapper_actions)
    if not torch.allclose(
        native_actions,
        wrapper_actions,
        atol=1.0e-6,
        rtol=1.0e-5,
    ):
        max_error = torch.max(torch.abs(native_actions - wrapper_actions)).item()
        raise RuntimeError(
            "Export wrapper differs from native inference; max error={:.3e}".format(
                max_error
            )
        )

    scripted = torch.jit.script(wrapper)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output_path))
    loaded = torch.jit.load(str(output_path), map_location="cpu")
    loaded.eval()

    wrapper.reset()
    loaded.reset()
    with torch.no_grad():
        expected = torch.stack([wrapper(obs) for obs in observations])
        actual = torch.stack([loaded(obs) for obs in observations])
    if not torch.allclose(expected, actual, atol=1.0e-6, rtol=1.0e-5):
        max_error = torch.max(torch.abs(expected - actual)).item()
        raise RuntimeError(
            "Reloaded TorchScript differs from wrapper; max error={:.3e}".format(
                max_error
            )
        )

    metadata = _export_metadata(
        config=config,
        dataset_metadata=dataset_metadata,
        checkpoint_path=checkpoint_path,
        checkpoint_iteration=int(checkpoint.get("iter", -1)),
        output_path=output_path,
        observation_dim=observation_dim,
    )
    metadata_path = output_path.with_suffix(".metadata.json")
    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    print("checkpoint       :", checkpoint_path)
    print("iteration        :", metadata["checkpoint_iteration"])
    print("observation dim  :", observation_dim)
    print("action dim       :", config["env"]["num_actions"])
    print("native max error :", float(torch.max(torch.abs(
        native_actions - wrapper_actions
    ))))
    print("torchscript      :", output_path)
    print("metadata         :", metadata_path)
    return output_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Student model_<iteration>.pt checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Training config.json; defaults to the checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output TorchScript path.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    config_path = (
        args.config.expanduser().resolve()
        if args.config is not None
        else checkpoint_path.parent / "config.json"
    )
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else _default_output(checkpoint_path)
    )

    export_policy(checkpoint_path, config_path, output_path)


if __name__ == "__main__":
    main()
