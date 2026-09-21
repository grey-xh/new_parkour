#!/usr/bin/env python3
"""Run an exported Go2 Leap depth student in a one-gap MuJoCo scene.

The policy and its adjacent metadata file are produced by
``export_leap_student.py``.  This runtime reproduces the raw 3120-dimensional
observation, recurrent reset, camera refresh/latency, proprioceptive latency,
and the 50 Hz position-target PD control used during Isaac Gym training.
"""

import argparse
from collections import deque
import copy
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F


CAMERA_NAME = "leap_depth_camera"
FOOT_GEOM_NAMES = ("FL", "FR", "RL", "RR")


def _mean_range(value):
    if isinstance(value, (list, tuple)):
        return 0.5 * (float(value[0]) + float(value[1]))
    return float(value)


def _fmt(values):
    return " ".join("{:.10g}".format(float(value)) for value in values)


def _camera_quaternion(camera):
    """Convert the Isaac camera convention to a MuJoCo camera quaternion."""
    rotation = camera["rotation"]
    if isinstance(rotation, dict):
        roll, pitch, yaw = (
            0.5 * (np.asarray(rotation["lower"]) + np.asarray(rotation["upper"]))
        )
    else:
        roll, pitch, yaw = map(float, rotation)

    # Isaac: +X forward, -Y right, +Z up.
    # MuJoCo camera: -Z forward, +X right, +Y up.
    isaac_to_mujoco_camera = np.asarray(
        [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    camera_to_body = (
        Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
        @ isaac_to_mujoco_camera
    )
    xyzw = Rotation.from_matrix(camera_to_body).as_quat()
    return np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])


def _camera_position(camera):
    position = camera["position"]
    if isinstance(position, dict):
        return np.asarray(position["mean"], dtype=np.float64)
    return np.asarray(position, dtype=np.float64)


def _vertical_fov(horizontal_fov_degrees, height, width):
    horizontal = math.radians(float(horizontal_fov_degrees))
    vertical = 2.0 * math.atan(math.tan(0.5 * horizontal) * height / width)
    return math.degrees(vertical)


def build_model(
    xml_path,
    scene_path,
    metadata,
    gap_starts,
    gap_width,
    gap_depth,
):
    """Build a Go2 scene in memory without modifying the source robot XML.

    ``scene.xml`` owns viewer-only assets, lights and visual settings.  The
    gap geometry is deliberately created here from command-line arguments, so
    each launch may use arbitrary gap positions, widths and depths.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    scene_root = ET.parse(scene_path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((xml_path.parent / "assets").resolve()))

    sim_dt = float(metadata["control"]["sim_dt_s"])
    option = root.find("option")
    option.set("timestep", str(sim_dt))

    camera = metadata["camera"]
    raw_height, raw_width = map(int, camera["resolution"])
    horizontal_fov = _mean_range(camera["horizontal_fov"])
    vertical_fov = _vertical_fov(horizontal_fov, raw_height, raw_width)
    base = root.find(".//body[@name='base_link']")
    ET.SubElement(
        base,
        "camera",
        name=CAMERA_NAME,
        pos=_fmt(_camera_position(camera)),
        quat=_fmt(_camera_quaternion(camera)),
        fovy="{:.10g}".format(vertical_fov),
    )

    # Import only presentation settings from scene.xml.  In particular, do not
    # import its floor/hfield geoms: they would collide with, and hide, the
    # command-line generated gaps below.
    asset = root.find("asset")
    scene_asset = scene_root.find("asset")
    if scene_asset is not None:
        for definition in scene_asset:
            if definition.tag in ("texture", "material"):
                asset.append(copy.deepcopy(definition))

    scene_visual = scene_root.find("visual")
    if scene_visual is not None:
        existing_visual = root.find("visual")
        if existing_visual is not None:
            root.remove(existing_visual)
        root.append(copy.deepcopy(scene_visual))

    worldbody = root.find("worldbody")
    scene_worldbody = scene_root.find("worldbody")
    if scene_worldbody is not None:
        for element in scene_worldbody:
            if element.tag == "light":
                worldbody.append(copy.deepcopy(element))
    track_half_width = 1.6
    floor_thickness = 0.08
    before_start = -2.0
    gap_starts = np.asarray(gap_starts, dtype=np.float64)
    gap_ends = gap_starts + float(gap_width)
    after_end = float(gap_ends[-1] + 4.0)

    def add_box(name, x0, x1, top, rgba, friction="0.6 0.02 0.01", material=None):
        attributes = dict(
            name=name,
            type="box",
            pos=_fmt([
                0.5 * (x0 + x1),
                0.0,
                top - 0.5 * floor_thickness,
            ]),
            size=_fmt([
                0.5 * (x1 - x0),
                track_half_width,
                0.5 * floor_thickness,
            ]),
            rgba=rgba,
            friction=friction,
            condim="3",
        )
        if material is not None:
            attributes["material"] = material
        ET.SubElement(
            worldbody,
            "geom",
            **attributes,
        )

    track_cursor = before_start
    for gap_index, (gap_start, gap_end) in enumerate(
        zip(gap_starts, gap_ends),
        start=1,
    ):
        add_box(
            "track_before_gap_{}".format(gap_index),
            track_cursor,
            gap_start,
            0.0,
            ".45 .48 .50 1",
            material="groundplane",
        )
        add_box(
            "gap_bottom_{}".format(gap_index),
            gap_start,
            gap_end,
            -gap_depth,
            ".20 .14 .08 1",
        )
        track_cursor = gap_end
    add_box(
        "track_after_gaps",
        track_cursor,
        after_end,
        0.0,
        ".45 .48 .50 1",
        material="groundplane",
    )
    ET.SubElement(
        worldbody,
        "light",
        name="track_light",
        pos=_fmt([0.5 * (gap_starts[0] + gap_ends[-1]), 0.0, 4.0]),
        dir="0 0 -1",
        diffuse=".9 .9 .9",
        ambient=".35 .35 .35",
    )

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offwidth", str(raw_width))
    global_visual.set("offheight", str(raw_height))
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml)


def _filled_history(length, value):
    """Create an Isaac-style fixed-length observation history."""
    return deque(
        (np.asarray(value).copy() for _ in range(int(length))),
        maxlen=int(length),
    )


class TorchScriptPolicyRuntime:
    backend = "torchscript"

    def __init__(self, policy_path, device):
        self.device = torch.device(device)
        self.module = torch.jit.load(
            str(policy_path),
            map_location=self.device,
        ).eval()
        self.reset()

    def reset(self):
        self.module.reset()

    def infer(self, observation):
        with torch.no_grad():
            return self.module(
                torch.from_numpy(observation).to(self.device)
            ).cpu().numpy()


class OnnxPolicyRuntime:
    backend = "onnxruntime"

    def __init__(self, policy_path, device):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Loading an .onnx policy requires onnxruntime. Install it "
                "with: python -m pip install onnxruntime"
            ) from exc

        available = ort.get_available_providers()
        if str(device).startswith("cuda") and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(policy_path),
            providers=providers,
        )
        self.provider = self.session.get_providers()[0]

        required_inputs = {
            "observation",
            "estimator_hidden_in",
            "actor_hidden_in",
        }
        input_map = {item.name: item for item in self.session.get_inputs()}
        missing = required_inputs.difference(input_map)
        if missing:
            raise ValueError(
                "ONNX policy is missing required inputs: {}".format(
                    sorted(missing)
                )
            )

        def fixed_shape(name):
            shape = input_map[name].shape
            if any(not isinstance(size, int) for size in shape):
                raise ValueError(
                    "ONNX input {!r} must have a fixed deployment shape; "
                    "got {}".format(name, shape)
                )
            return tuple(shape)

        self.observation_shape = fixed_shape("observation")
        self.estimator_hidden_shape = fixed_shape("estimator_hidden_in")
        self.actor_hidden_shape = fixed_shape("actor_hidden_in")

        required_outputs = {
            "action",
            "estimator_hidden_out",
            "actor_hidden_out",
            "estimated_linear_velocity",
        }
        output_names = {item.name for item in self.session.get_outputs()}
        missing = required_outputs.difference(output_names)
        if missing:
            raise ValueError(
                "ONNX policy is missing required outputs: {}".format(
                    sorted(missing)
                )
            )
        self.reset()

    def reset(self):
        self.estimator_hidden = np.zeros(
            self.estimator_hidden_shape,
            dtype=np.float32,
        )
        self.actor_hidden = np.zeros(
            self.actor_hidden_shape,
            dtype=np.float32,
        )
        self.estimated_linear_velocity = np.zeros(3, dtype=np.float32)

    def infer(self, observation):
        (
            action,
            self.estimator_hidden,
            self.actor_hidden,
            estimated_velocity,
        ) = self.session.run(
            [
                "action",
                "estimator_hidden_out",
                "actor_hidden_out",
                "estimated_linear_velocity",
            ],
            {
                "observation": np.asarray(
                    observation,
                    dtype=np.float32,
                ).reshape(self.observation_shape),
                "estimator_hidden_in": self.estimator_hidden,
                "actor_hidden_in": self.actor_hidden,
            },
        )
        self.estimated_linear_velocity = estimated_velocity.reshape(-1)
        return action.reshape(-1)


class LeapStudentMujoco:
    def __init__(
        self,
        policy_path,
        metadata_path,
        xml_path,
        scene_path,
        gap_start,
        gap_width,
        gap_depth,
        command_velocity,
        device,
        num_gaps=1,
        gap_spacing=2.4,
        added_base_mass=0.0,
        show_depth=False,
        model_builder=build_model,
        settle_duration_s=0.0,
        prime_observation_history=False,
    ):
        with metadata_path.open("r") as file:
            self.metadata = json.load(file)
        self.device = torch.device(device)
        if policy_path.suffix.lower() == ".onnx":
            self.policy_runtime = OnnxPolicyRuntime(policy_path, device)
        else:
            self.policy_runtime = TorchScriptPolicyRuntime(policy_path, device)
        self.policy_backend = self.policy_runtime.backend
        self.settle_duration_s = float(settle_duration_s)
        if self.settle_duration_s < 0.0:
            raise ValueError("settle_duration_s cannot be negative")
        self.prime_observation_history = bool(prime_observation_history)

        if int(num_gaps) < 1:
            raise ValueError("--num_gaps must be at least 1")
        if float(gap_width) <= 0.0:
            raise ValueError("--gap_width must be positive")
        if int(num_gaps) > 1 and float(gap_spacing) <= float(gap_width):
            raise ValueError(
                "--gap_spacing must be greater than --gap_width when "
                "using multiple gaps"
            )
        self.num_gaps = int(num_gaps)
        self.gap_spacing = float(gap_spacing)
        self.gap_starts = (
            float(gap_start)
            + np.arange(self.num_gaps, dtype=np.float64) * self.gap_spacing
        )
        self.gap_ends = self.gap_starts + float(gap_width)

        self.model = model_builder(
            xml_path,
            scene_path,
            self.metadata,
            self.gap_starts,
            gap_width,
            gap_depth,
        )
        self.data = mujoco.MjData(self.model)
        self.added_base_mass = float(added_base_mass)
        if self.added_base_mass != 0.0:
            base_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link"
            )
            self.model.body_mass[base_body_id] += self.added_base_mass
            if self.model.body_mass[base_body_id] <= 0.0:
                raise ValueError(
                    "--added_base_mass makes base_link mass non-positive"
                )
            mujoco.mj_setConst(self.model, self.data)
        self.gap_start = float(self.gap_starts[0])
        self.gap_end = float(self.gap_ends[-1])
        self.gap_depth = float(gap_depth)
        self.command = np.asarray([command_velocity, 0.0, 0.0])

        control = self.metadata["control"]
        self.sim_dt = float(control["sim_dt_s"])
        self.control_dt = float(control["control_dt_s"])
        ratio = self.control_dt / self.sim_dt
        self.decimation = int(round(ratio))
        if not math.isclose(ratio, self.decimation, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("control_dt_s must be an integer multiple of sim_dt_s")
        self.action_scale = float(control["action_scale"])
        self.clip_actions = float(control["clip_actions"])
        self.kp = float(next(iter(control["stiffness"].values())))
        self.kd = float(next(iter(control["damping"].values())))

        self.joint_names = list(control["default_joint_angles"])
        self.default_joint_positions = np.asarray(
            [control["default_joint_angles"][name] for name in self.joint_names],
            dtype=np.float64,
        )
        self.qpos_indices = np.asarray([
            self.model.jnt_qposadr[
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
            ]
            for name in self.joint_names
        ])
        self.qvel_indices = np.asarray([
            self.model.jnt_dofadr[
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
            ]
            for name in self.joint_names
        ])
        joint_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.joint_names
        ])
        actuator_joint_ids = self.model.actuator_trnid[:, 0]
        self.actuator_indices = np.asarray([
            int(np.where(actuator_joint_ids == joint_id)[0][0])
            for joint_id in joint_ids
        ])
        self.torque_low = self.model.actuator_ctrlrange[
            self.actuator_indices, 0
        ].copy()
        self.torque_high = self.model.actuator_ctrlrange[
            self.actuator_indices, 1
        ].copy()

        camera = self.metadata["camera"]
        self.raw_height, self.raw_width = map(int, camera["resolution"])
        self.renderer = mujoco.Renderer(
            self.model,
            height=self.raw_height,
            width=self.raw_width,
        )
        self.renderer.enable_depth_rendering()
        self.depth_refresh_s = float(camera["refresh_duration"])
        self.depth_latency_s = _mean_range(camera["latency_range"])
        depth_refresh_ratio = self.depth_refresh_s / self.control_dt
        self.depth_refresh_steps = int(round(depth_refresh_ratio))
        if not math.isclose(
            depth_refresh_ratio,
            self.depth_refresh_steps,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "camera refresh_duration must be an integer multiple of "
                "control_dt_s"
            )
        # Match LeggedRobotNoisy._get_forward_depth_obs exactly.  The +1 is
        # required because Python ``-0`` selects the oldest entry while zero
        # latency must select the newest entry at index ``-1``.
        self.depth_frame_select = int(
            self.depth_latency_s / self.control_dt
        ) + 1
        self.depth_buffer_length = int(
            max(camera["latency_range"]) / self.control_dt
        ) + 1
        sensors = self.metadata.get("sensors", {})
        proprio = sensors.get("proprioception", {})
        self.proprio_latency_s = _mean_range(
            proprio.get("latency_range", [0.0, 0.0])
        )
        proprio_latency_range = proprio.get("latency_range", [0.0, 0.0])
        self.proprio_delayed_frames = int(
            self.proprio_latency_s / self.control_dt + 1
        )
        self.proprio_buffer_length = int(
            max(proprio_latency_range) / self.control_dt
        ) + 1
        output_height, output_width = map(
            int, camera["output_resolution"]
        )
        self.output_height = output_height
        self.output_width = output_width
        self.show_depth = bool(show_depth)
        self._depth_figure = None
        self._depth_artist = None
        self.zero_depth = np.zeros(
            output_height * output_width,
            dtype=np.float32,
        )
        self.depth_history = _filled_history(
            self.depth_buffer_length,
            self.zero_depth,
        )
        self.proprio_history = _filled_history(
            self.proprio_buffer_length,
            np.zeros(33, dtype=np.float32),
        )

        self.base_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link"
        )
        self.foot_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in FOOT_GEOM_NAMES
        }
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float32)
        self.control_step_index = 0
        self.depth_delayed_frames = 0
        self.depth_output = self.zero_depth.copy()
        self.latest_target = self.default_joint_positions.copy()
        self._reset_state()

    def _reset_state(self):
        mujoco.mj_resetData(self.model, self.data)
        initial = self.metadata.get("initial_state", {})
        position = np.asarray(initial.get("pos", [0.4, 0.0, 0.7]), dtype=float)
        position[0] = 0.4
        rotation_xyzw = np.asarray(
            initial.get("rot", [0.0, 0.0, 0.0, 1.0]),
            dtype=float,
        )
        self.data.qpos[:3] = position
        self.data.qpos[3:7] = rotation_xyzw[[3, 0, 1, 2]]
        self.data.qpos[self.qpos_indices] = self.default_joint_positions
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # A physical robot is standing under low-level PD control before the
        # learned policy starts.  Optionally reproduce that hand-off instead
        # of feeding the policy a falling robot and all-zero latency queues.
        settle_steps = int(round(self.settle_duration_s / self.sim_dt))
        for _ in range(settle_steps):
            position = self.data.qpos[self.qpos_indices]
            velocity = self.data.qvel[self.qvel_indices]
            torque = self.kp * (
                self.default_joint_positions - position
            ) - self.kd * velocity
            self.data.ctrl[self.actuator_indices] = np.clip(
                torque, self.torque_low, self.torque_high
            )
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.policy_runtime.reset()
        self.last_action.fill(0.0)
        self.control_step_index = 0
        self.depth_delayed_frames = 0
        self.depth_output = self.zero_depth.copy()
        self.depth_history = _filled_history(
            self.depth_buffer_length,
            self.zero_depth,
        )
        self.proprio_history = _filled_history(
            self.proprio_buffer_length,
            np.zeros(33, dtype=np.float32),
        )
        if self.prime_observation_history:
            current_proprioception = self._current_proprioception()
            current_depth = self._capture_depth()
            self.proprio_history = _filled_history(
                self.proprio_buffer_length,
                current_proprioception,
            )
            self.depth_history = _filled_history(
                self.depth_buffer_length,
                current_depth,
            )

    def _preprocess_depth(self, depth):
        preprocessing = self.metadata["observation"]["depth_preprocessing"]
        minimum, maximum = map(float, preprocessing["clip_range_m"])
        image = np.clip(depth, minimum, maximum)
        image = (image - minimum) / (maximum - minimum)
        top, bottom = map(int, preprocessing["crop_top_bottom"])
        left, right = map(int, preprocessing["crop_left_right"])
        h_stop = image.shape[0] - bottom if bottom else image.shape[0]
        w_stop = image.shape[1] - right if right else image.shape[1]
        image = image[top:h_stop, left:w_stop]
        tensor = torch.from_numpy(image).reshape(1, 1, *image.shape)
        resized = F.interpolate(
            tensor,
            size=tuple(preprocessing["resize_hw"]),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return resized.clamp_(0.0, 1.0).reshape(-1).numpy().astype(np.float32)

    def _capture_depth(self):
        self.renderer.update_scene(self.data, camera=CAMERA_NAME)
        return self._preprocess_depth(self.renderer.render())

    def _update_depth_display(self, processed):
        """Display the exact normalized 48x64 frame entering the delay queue."""
        if not self.show_depth:
            return
        import matplotlib.pyplot as plt

        image = processed.reshape(self.output_height, self.output_width)
        if self._depth_figure is None:
            plt.ion()
            self._depth_figure, axes = plt.subplots(figsize=(6.4, 4.8))
            self._depth_artist = axes.imshow(
                image,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            axes.set_title(
                "MuJoCo policy depth (normalized {}x{})".format(
                    self.output_height, self.output_width
                )
            )
            axes.set_xlabel("pixel x")
            axes.set_ylabel("pixel y")
            self._depth_figure.colorbar(
                self._depth_artist, ax=axes, label="normalized depth"
            )
            self._depth_figure.tight_layout()
        else:
            if not plt.fignum_exists(self._depth_figure.number):
                self.show_depth = False
                return
            self._depth_artist.set_data(image)
        self._depth_figure.canvas.draw_idle()
        self._depth_figure.canvas.flush_events()
        plt.pause(0.001)

    def _current_proprioception(self):
        body_velocity = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.base_body_id,
            body_velocity,
            0,
        )
        body_rotation = self.data.xmat[self.base_body_id].reshape(3, 3)
        # MuJoCo's local body velocity follows the inertial principal axes.
        # Go2's base inertia is rotated relative to base_link, whereas Isaac
        # Gym reports angular velocity in the base-link frame.  Convert the
        # world-oriented angular velocity explicitly into base_link.
        angular_velocity = body_rotation.T @ body_velocity[:3]
        projected_gravity = body_rotation.T @ np.asarray([0.0, 0.0, -1.0])
        joint_positions = self.data.qpos[self.qpos_indices]
        joint_velocities = self.data.qvel[self.qvel_indices]
        return np.concatenate([
            angular_velocity,
            projected_gravity,
            self.command,
            joint_positions - self.default_joint_positions,
            joint_velocities,
        ]).astype(np.float32)

    def _build_observation(self):
        # mj_step ends with integration; refresh Cartesian body quantities so
        # they correspond to the latest qpos/qvel at this control boundary.
        mujoco.mj_forward(self.model, self.data)
        self.proprio_history.append(self._current_proprioception())
        proprio = self.proprio_history[-self.proprio_delayed_frames].copy()
        angular_velocity = proprio[0:3]
        projected_gravity = proprio[3:6]
        delayed_command = proprio[6:9]
        joint_positions = proprio[9:21]
        joint_velocities = proprio[21:33]

        # Isaac Gym renders into the latency buffer every 50 Hz step, but only
        # delivers a new selected frame at the configured 10 Hz refresh.  The
        # delivered image is held bit-identically between refreshes.
        self.depth_history.append(self._capture_depth())
        deliver_depth = (
            self.control_step_index % self.depth_refresh_steps == 0
            or self.depth_delayed_frames == 0
        )
        if deliver_depth:
            self.depth_output = self.depth_history[
                -min(self.depth_frame_select, self.depth_buffer_length)
            ].copy()
            self.depth_delayed_frames = self.depth_frame_select
        depth = self.depth_output.copy()
        # Show the delayed frame that is actually concatenated into this
        # policy observation, rather than the newly captured camera frame.
        self._update_depth_display(depth)
        self.control_step_index += 1

        scales = self.metadata["observation"]["scales"]
        command_scale = np.asarray(scales["commands"], dtype=np.float32)
        observation = np.concatenate([
            np.zeros(3, dtype=np.float32),
            angular_velocity * float(scales["ang_vel"]),
            projected_gravity,
            delayed_command * command_scale,
            joint_positions * float(scales["dof_pos"]),
            joint_velocities * float(scales["dof_vel"]),
            self.last_action,
            depth * float(scales["forward_depth"]),
        ]).astype(np.float32)

        interface = self.metadata["interface"]
        if "input_shape" in interface:
            expected = int(interface["input_shape"][0])
        else:
            expected = int(
                interface["inputs"]["observation"]["shape"][-1]
            )
        if observation.shape != (expected,):
            raise RuntimeError(
                "Built observation {}, expected {}".format(
                    observation.shape, (expected,)
                )
            )
        clip = float(self.metadata["observation"]["clip"])
        return np.clip(observation, -clip, clip)

    def _policy_step(self):
        observation = self._build_observation()
        action = self.policy_runtime.infer(observation)
        action = np.clip(action, -self.clip_actions, self.clip_actions)
        if not np.isfinite(action).all():
            raise FloatingPointError("The policy produced NaN or Inf")
        self.last_action = action.astype(np.float32)
        self.latest_target = (
            self.default_joint_positions + self.action_scale * action
        )
        return observation, action

    def _physics_step(self):
        position = self.data.qpos[self.qpos_indices]
        velocity = self.data.qvel[self.qvel_indices]
        torque = self.kp * (self.latest_target - position) - self.kd * velocity
        torque = np.clip(torque, self.torque_low, self.torque_high)
        self.data.ctrl[self.actuator_indices] = torque
        mujoco.mj_step(self.model, self.data)
        return torque

    def _base_euler(self):
        quaternion_wxyz = self.data.qpos[3:7]
        rotation = Rotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]])
        return rotation.as_euler("XYZ")

    def _foot_contacts(self):
        count = 0
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if (
                int(contact.geom1) not in self.foot_geom_ids
                and int(contact.geom2) not in self.foot_geom_ids
            ):
                continue
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(
                self.model, self.data, contact_index, force
            )
            if force[0] > 1.0:
                count += 1
        return count

    def run(
        self,
        duration_s,
        viewer=False,
        realtime=False,
        keep_viewer_open=False,
        loop_after_success=False,
    ):
        duration_s = float(duration_s)
        if duration_s < 0.0:
            raise ValueError("--duration cannot be negative")
        if duration_s == 0.0 and not (loop_after_success and viewer):
            raise ValueError(
                "--duration 0 requires both --loop and --viewer so the "
                "simulation can be stopped by closing the window"
            )

        passive_viewer = None
        if viewer:
            import mujoco.viewer
            passive_viewer = mujoco.viewer.launch_passive(
                self.model, self.data
            )

        stable_steps = 0
        completed_cycles = 0
        stop_reason = None
        max_x = float(self.data.qpos[0])
        max_abs_action = 0.0
        max_abs_torque = 0.0
        max_control_steps = (
            None
            if duration_s == 0.0
            else int(math.ceil(duration_s / self.control_dt))
        )
        total_control_steps = 0
        start_wall_time = time.monotonic()

        try:
            while (
                max_control_steps is None
                or total_control_steps < max_control_steps
            ):
                if (
                    passive_viewer is not None
                    and not passive_viewer.is_running()
                ):
                    stop_reason = "viewer_closed"
                    break

                _, action = self._policy_step()
                max_abs_action = max(max_abs_action, float(np.abs(action).max()))
                for _ in range(self.decimation):
                    torque = self._physics_step()
                    max_abs_torque = max(
                        max_abs_torque, float(np.abs(torque).max())
                    )
                total_control_steps += 1
                max_x = max(max_x, float(self.data.qpos[0]))

                roll, pitch, _ = self._base_euler()
                base_height = float(self.data.qpos[2])
                past_gap = self.data.qpos[0] >= self.gap_ends[-1] + 0.5
                stable = (
                    past_gap
                    and 0.15 <= base_height <= 0.80
                    and abs(roll) <= 0.60
                    and abs(pitch) <= 0.70
                    and self._foot_contacts() >= 1
                )
                stable_steps = stable_steps + 1 if stable else 0
                if stable_steps >= 5:
                    completed_cycles += 1
                    if not loop_after_success:
                        stop_reason = (
                            "passed_leap"
                            if self.num_gaps == 1
                            else "passed_all_gaps"
                        )
                        break
                    print(
                        "[CYCLE {:04d}] passed {} gap(s); resetting to "
                        "the start.".format(completed_cycles, self.num_gaps)
                    )
                    self._reset_state()
                    stable_steps = 0
                else:
                    if base_height < -0.10:
                        stop_reason = "fell_below_track"
                        break
                    if abs(roll) > 1.4 or abs(pitch) > 1.6:
                        stop_reason = "orientation_safety_limit"
                        break

                if passive_viewer is not None:
                    passive_viewer.sync()
                if realtime:
                    deadline = start_wall_time + (
                        total_control_steps * self.control_dt
                    )
                    time.sleep(max(0.0, deadline - time.monotonic()))
        except KeyboardInterrupt:
            stop_reason = "user_interrupted"
        finally:
            if passive_viewer is not None:
                if keep_viewer_open:
                    print(
                        "\n[INFO] Simulation stopped: {}".format(
                            stop_reason or "duration_complete"
                        )
                    )
                    print(
                        "[INFO] Viewer will remain open. Close the MuJoCo "
                        "window or press Ctrl+C in this terminal to exit."
                    )
                    try:
                        while passive_viewer.is_running():
                            passive_viewer.sync()
                            time.sleep(0.02)
                    except KeyboardInterrupt:
                        print("\n[INFO] Closing MuJoCo viewer.")
                passive_viewer.close()
            if self._depth_figure is not None:
                import matplotlib.pyplot as plt
                plt.close(self._depth_figure)
            self.renderer.close()

        if stop_reason is None:
            stop_reason = (
                "loop_duration_complete"
                if loop_after_success
                else "timeout_before_stable_landing"
            )
        success = completed_cycles > 0
        return {
            "success": success,
            "reason": stop_reason,
            "simulated_time_s": total_control_steps * self.control_dt,
            "control_steps": total_control_steps,
            "num_gaps": self.num_gaps,
            "gap_starts_m": self.gap_starts.tolist(),
            "gap_ends_m": self.gap_ends.tolist(),
            "gap_spacing_m": self.gap_spacing,
            "gap_start_m": self.gap_start,
            "gap_end_m": self.gap_end,
            "gap_width_m": float(self.gap_ends[0] - self.gap_starts[0]),
            "gap_depth_m": self.gap_depth,
            "loop_after_success": bool(loop_after_success),
            "completed_cycles": completed_cycles,
            "final_base_position": self.data.qpos[:3].tolist(),
            "max_base_x_m": max_x,
            "max_abs_action": max_abs_action,
            "max_abs_torque_nm": max_abs_torque,
            "depth_latency_s": self.depth_latency_s,
            "proprio_latency_s": self.proprio_latency_s,
            "added_base_mass_kg": self.added_base_mass,
            "base_mass_kg": float(self.model.body_mass[self.base_body_id]),
            "policy_backend": self.policy_backend,
        }


def main():
    script_dir = Path(__file__).resolve().parent
    repository_root = script_dir.parents[2]
    default_xml = (
        repository_root
        / "legged_gym"
        / "resources"
        / "robots"
        / "go2"
        / "go2.xml"
    )
    default_scene = (
        repository_root
        / "legged_gym"
        / "resources"
        / "robots"
        / "go2"
        / "scene.xml"
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--go2_xml", type=Path, default=default_xml)
    parser.add_argument(
        "--scene_xml",
        type=Path,
        default=default_scene,
        help=(
            "Scene appearance source (assets, lights and visual settings). "
            "Gap geometry remains controlled by the --gap_* options."
        ),
    )
    parser.add_argument("--gap_start", type=float, default=2.4)
    parser.add_argument("--gap_width", type=float, default=0.55)
    parser.add_argument("--gap_depth", type=float, default=0.60)
    parser.add_argument(
        "--num_gaps",
        type=int,
        default=1,
        help="Number of identical gaps placed in front of the robot.",
    )
    parser.add_argument(
        "--gap_spacing",
        type=float,
        default=2.4,
        help=(
            "Start-to-start distance between consecutive gaps in metres. "
            "The Isaac BarrierTrack obstacle-block length is 2.4 m."
        ),
    )
    parser.add_argument("--command_velocity", type=float, default=1.65)
    parser.add_argument(
        "--duration",
        type=float,
        default=8.0,
        help=(
            "Total simulated duration in seconds. With --loop --viewer, "
            "use 0 to run until the viewer is closed or Ctrl+C is pressed."
        ),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--added_base_mass",
        type=float,
        default=0.0,
        help=(
            "Mass added to MuJoCo base_link in kg. The Isaac training "
            "configuration sampled +1 to +3 kg; use 2.0 for its midpoint."
        ),
    )
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument(
        "--loop",
        action="store_true",
        help=(
            "After all gaps are passed and landing is stable, reset the "
            "robot, recurrent policy, and sensor histories and start again."
        ),
    )
    parser.add_argument(
        "--show_depth",
        action="store_true",
        help=(
            "Show the normalized 48x64 MuJoCo depth frame captured for the "
            "student policy."
        ),
    )
    parser.add_argument(
        "--keep_viewer_open",
        action="store_true",
        help=(
            "Keep the passive viewer open at the final pose after success, "
            "failure, or timeout. Close the window or press Ctrl+C to exit."
        ),
    )
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()

    policy_path = args.policy.expanduser().resolve()
    metadata_path = (
        args.metadata.expanduser().resolve()
        if args.metadata is not None
        else policy_path.with_suffix(".metadata.json")
    )
    xml_path = args.go2_xml.expanduser().resolve()
    scene_path = args.scene_xml.expanduser().resolve()
    for path in (policy_path, metadata_path, xml_path, scene_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    runtime = LeapStudentMujoco(
        policy_path=policy_path,
        metadata_path=metadata_path,
        xml_path=xml_path,
        scene_path=scene_path,
        gap_start=args.gap_start,
        gap_width=args.gap_width,
        gap_depth=args.gap_depth,
        num_gaps=args.num_gaps,
        gap_spacing=args.gap_spacing,
        command_velocity=args.command_velocity,
        device=args.device,
        added_base_mass=args.added_base_mass,
        show_depth=args.show_depth,
    )
    result = runtime.run(
        duration_s=args.duration,
        viewer=args.viewer,
        realtime=args.realtime,
        keep_viewer_open=args.keep_viewer_open,
        loop_after_success=args.loop,
    )
    result.update({
        "policy": str(policy_path),
        "metadata": str(metadata_path),
        "go2_xml": str(xml_path),
        "scene_xml": str(scene_path),
    })
    print(json.dumps(result, indent=2))
    if args.summary is not None:
        summary_path = args.summary.expanduser().resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w") as file:
            json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
