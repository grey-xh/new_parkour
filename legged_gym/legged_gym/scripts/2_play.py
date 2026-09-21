#!/usr/bin/env python3
"""Export the recurrent Go2 leap student to a deployment-ready ONNX graph.

The ONNX graph is deliberately stateless.  Both GRU hidden states are explicit
inputs and outputs so a real-robot controller can retain them between 50 Hz
control ticks and zero them whenever the robot/episode is reset.
"""

import argparse
import copy
import json
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from export_leap_student import (
    _build_actor_critic,
    _component_layout,
    _export_metadata,
    _indices_for_components,
    _load_dataset_metadata,
    _normalize_numpy_attributes,
    _sha256,
)


class LeapStudentOnnxPolicy(nn.Module):
    """One-step recurrent policy with explicit estimator and actor states."""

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
            raise ValueError("Leap ONNX export requires exactly one encoder")
        if actor_critic.memory_s.rnn.__class__ is not nn.GRU:
            raise TypeError("The state estimator must use a GRU")
        if actor_critic.memory_a.rnn.__class__ is not nn.GRU:
            raise TypeError("The actor must use a GRU")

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

    def forward(
        self,
        observation: torch.Tensor,
        estimator_hidden_in: torch.Tensor,
        actor_hidden_in: torch.Tensor,
    ):
        obs = observation.reshape(1, self.observation_dim)

        estimator_input = torch.index_select(
            obs,
            1,
            self.estimator_indices,
        )
        estimator_output, estimator_hidden_out = self.estimator_gru(
            estimator_input.unsqueeze(0),
            estimator_hidden_in,
        )
        estimated_linear_velocity = self.state_estimator(
            estimator_output.squeeze(0)
        )

        actor_obs = obs.clone()
        actor_obs.index_copy_(
            1,
            self.estimator_target_indices,
            estimated_linear_velocity,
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
        actor_output, actor_hidden_out = self.actor_gru(
            embedded_obs.unsqueeze(0),
            actor_hidden_in,
        )
        action = self.actor(actor_output.squeeze(0))
        return (
            action,
            estimator_hidden_out,
            actor_hidden_out,
            estimated_linear_velocity,
        )


def _default_output(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(
        checkpoint_path.stem + "_leap_student.onnx"
    )


def _onnx_metadata(
    config: Mapping,
    dataset_metadata: Mapping,
    checkpoint_path: Path,
    checkpoint_iteration: int,
    output_path: Path,
    observation_dim: int,
    estimator_shape: Sequence[int],
    actor_shape: Sequence[int],
) -> Mapping:
    metadata = _export_metadata(
        config=config,
        dataset_metadata=dataset_metadata,
        checkpoint_path=checkpoint_path,
        checkpoint_iteration=checkpoint_iteration,
        output_path=output_path,
        observation_dim=observation_dim,
    )
    metadata["format_version"] = 2
    metadata.pop("torchscript", None)
    metadata["onnx"] = str(output_path.resolve())
    metadata["onnx_sha256"] = _sha256(output_path)
    metadata["interface"] = {
        "stateful": False,
        "control_frequency_hz": 1.0 / (
            config["sim"]["dt"] * config["control"]["decimation"]
        ),
        "inputs": {
            "observation": {
                "shape": [1, observation_dim],
                "dtype": "float32",
            },
            "estimator_hidden_in": {
                "shape": list(estimator_shape),
                "dtype": "float32",
            },
            "actor_hidden_in": {
                "shape": list(actor_shape),
                "dtype": "float32",
            },
        },
        "outputs": {
            "action": {
                "shape": [1, int(config["env"]["num_actions"])],
                "dtype": "float32",
            },
            "estimator_hidden_out": {
                "shape": list(estimator_shape),
                "dtype": "float32",
            },
            "actor_hidden_out": {
                "shape": list(actor_shape),
                "dtype": "float32",
            },
            "estimated_linear_velocity": {
                "shape": [1, 3],
                "dtype": "float32",
            },
        },
        "state_update": {
            "estimator_hidden_in": "estimator_hidden_out",
            "actor_hidden_in": "actor_hidden_out",
            "reset": "Fill both hidden-state inputs with zeros.",
        },
    }
    metadata["notes"] = [
        "The observation input must already be scaled and clipped.",
        "Feed both hidden-state outputs back as inputs on the next 50 Hz tick.",
        "Zero both hidden states whenever the robot or episode is reset.",
        "Keep the training joint order when building observations and applying actions.",
        "Depth refresh and sensor latency must be reproduced by the target runtime.",
    ]
    return metadata


def export_policy(
    checkpoint_path: Path,
    config_path: Path,
    output_path: Path,
    opset: int,
):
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
    estimator_indices = _indices_for_components(
        layout,
        config["policy"]["estimator_obs_components"],
    )
    target_indices = _indices_for_components(
        layout,
        config["policy"]["estimator_target_components"],
    )

    wrapper = LeapStudentOnnxPolicy(
        actor_critic=actor_critic,
        observation_dim=observation_dim,
        depth_slice=(depth_start, depth_stop),
        depth_shape=obs_segments["forward_depth"],
        estimator_indices=estimator_indices,
        estimator_target_indices=target_indices,
    ).eval()

    estimator_shape = (
        wrapper.estimator_gru.num_layers,
        1,
        wrapper.estimator_gru.hidden_size,
    )
    actor_shape = (
        wrapper.actor_gru.num_layers,
        1,
        wrapper.actor_gru.hidden_size,
    )
    example_observation = torch.zeros(1, observation_dim, dtype=torch.float32)
    example_observation[:, depth_start:depth_stop] = torch.rand(
        1,
        depth_stop - depth_start,
    )
    example_estimator_hidden = torch.zeros(estimator_shape, dtype=torch.float32)
    example_actor_hidden = torch.zeros(actor_shape, dtype=torch.float32)

    # Validate multiple recurrent steps against the native checkpoint before
    # producing an interchange-format model.
    torch.manual_seed(1)
    observations = torch.randn(8, observation_dim)
    observations[:, depth_start:depth_stop] = torch.rand(
        8,
        depth_stop - depth_start,
    )
    actor_critic.reset()
    estimator_hidden = example_estimator_hidden
    actor_hidden = example_actor_hidden
    native_actions = []
    wrapper_actions = []
    with torch.no_grad():
        for observation in observations:
            native_actions.append(
                actor_critic.act_inference(observation.unsqueeze(0))[0]
            )
            (
                action,
                estimator_hidden,
                actor_hidden,
                _,
            ) = wrapper(
                observation.unsqueeze(0),
                estimator_hidden,
                actor_hidden,
            )
            wrapper_actions.append(action[0])
    native_actions = torch.stack(native_actions)
    wrapper_actions = torch.stack(wrapper_actions)
    if not torch.allclose(
        native_actions,
        wrapper_actions,
        atol=1.0e-6,
        rtol=1.0e-5,
    ):
        max_error = torch.max(
            torch.abs(native_actions - wrapper_actions)
        ).item()
        raise RuntimeError(
            "ONNX wrapper differs from native inference; max error={:.3e}".format(
                max_error
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (
            example_observation,
            example_estimator_hidden,
            example_actor_hidden,
        ),
        str(output_path),
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=[
            "observation",
            "estimator_hidden_in",
            "actor_hidden_in",
        ],
        output_names=[
            "action",
            "estimator_hidden_out",
            "actor_hidden_out",
            "estimated_linear_velocity",
        ],
    )

    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError(
            "The onnx package is required to validate the exported graph"
        ) from exc
    model = onnx.load(str(output_path))
    onnx.checker.check_model(model, full_check=True)

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for numerical export validation"
        ) from exc
    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )
    estimator_hidden_np = np.zeros(estimator_shape, dtype=np.float32)
    actor_hidden_np = np.zeros(actor_shape, dtype=np.float32)
    ort_actions = []
    for observation in observations.numpy():
        (
            action,
            estimator_hidden_np,
            actor_hidden_np,
            _,
        ) = session.run(
            None,
            {
                "observation": observation.reshape(1, -1),
                "estimator_hidden_in": estimator_hidden_np,
                "actor_hidden_in": actor_hidden_np,
            },
        )
        ort_actions.append(action[0])
    ort_actions = np.stack(ort_actions)
    native_np = native_actions.detach().numpy()
    max_ort_error = float(np.max(np.abs(native_np - ort_actions)))
    if not np.allclose(native_np, ort_actions, atol=2.0e-5, rtol=1.0e-4):
        raise RuntimeError(
            "ONNX Runtime differs from native inference; max error={:.3e}".format(
                max_ort_error
            )
        )

    checkpoint_iteration = int(checkpoint.get("iter", -1))
    metadata = _onnx_metadata(
        config=config,
        dataset_metadata=dataset_metadata,
        checkpoint_path=checkpoint_path,
        checkpoint_iteration=checkpoint_iteration,
        output_path=output_path,
        observation_dim=observation_dim,
        estimator_shape=estimator_shape,
        actor_shape=actor_shape,
    )
    metadata_path = output_path.with_suffix(".metadata.json")
    with metadata_path.open("w") as f:
        json.dump(metadata, f, indent=2)

    print("checkpoint       :", checkpoint_path)
    print("iteration        :", checkpoint_iteration)
    print("observation      :", [1, observation_dim])
    print("estimator hidden :", list(estimator_shape))
    print("actor hidden     :", list(actor_shape))
    print("action           :", [1, int(config["env"]["num_actions"])])
    print("native max error :", float(torch.max(torch.abs(
        native_actions - wrapper_actions
    ))))
    print("onnx max error   :", max_ort_error)
    print("onnx             :", output_path)
    print("metadata         :", metadata_path)
    return output_path, metadata_path


def main():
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
        help="Output ONNX path.",
    )
    parser.add_argument("--opset", type=int, default=17)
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
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("--output must end with .onnx")

    export_policy(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        output_path=output_path,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
