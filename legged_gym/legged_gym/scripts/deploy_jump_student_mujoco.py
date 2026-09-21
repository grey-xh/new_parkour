#!/usr/bin/env python3
"""Deploy an exported Go2 Jump depth student in MuJoCo.

The ONNX/TorchScript interface, recurrent state, depth preprocessing, sensor
latency and 50 Hz PD controller are shared with ``deploy_leap_student_mujoco``.
This launcher differs only in terrain: it dynamically builds raised Jump
blocks rather than Leap pits.  Viewer styling is sourced from ``scene.xml``.
"""

import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import deploy_leap_student_mujoco as common


# The shared runtime renders this named camera.  Reusing the identifier is
# safe because each MuJoCo model is constructed independently.
CAMERA_NAME = common.CAMERA_NAME


def _fmt(values):
    return " ".join("{:.10g}".format(float(value)) for value in values)


def build_jump_model(
    robot_xml_path,
    scene_xml_path,
    metadata,
    jump_starts,
    jump_depth,
    jump_height,
):
    """Create a flat track with raised blocks defined by CLI parameters.

    ``scene.xml`` provides visual assets/lights only.  Its static floor and
    hfield are intentionally excluded, otherwise they could overlap a block
    or mask a command-line terrain change.
    """
    tree = ET.parse(robot_xml_path)
    root = tree.getroot()
    scene_root = ET.parse(scene_xml_path).getroot()
    root.find("compiler").set(
        "meshdir", str((robot_xml_path.parent / "assets").resolve())
    )
    root.find("option").set("timestep", str(metadata["control"]["sim_dt_s"]))

    camera_cfg = metadata["camera"]
    raw_height, raw_width = map(int, camera_cfg["resolution"])
    horizontal_fov = common._mean_range(camera_cfg["horizontal_fov"])
    vertical_fov = common._vertical_fov(horizontal_fov, raw_height, raw_width)
    base = root.find(".//body[@name='base_link']")
    ET.SubElement(
        base,
        "camera",
        name=CAMERA_NAME,
        pos=_fmt(common._camera_position(camera_cfg)),
        quat=_fmt(common._camera_quaternion(camera_cfg)),
        fovy="{:.10g}".format(vertical_fov),
    )

    # Reuse the scene's skybox, checker material and viewer appearance.
    assets = root.find("asset")
    scene_assets = scene_root.find("asset")
    if scene_assets is not None:
        for item in scene_assets:
            if item.tag in ("texture", "material"):
                assets.append(copy.deepcopy(item))
    scene_visual = scene_root.find("visual")
    if scene_visual is not None:
        existing_visual = root.find("visual")
        if existing_visual is not None:
            root.remove(existing_visual)
        root.append(copy.deepcopy(scene_visual))

    worldbody = root.find("worldbody")
    scene_worldbody = scene_root.find("worldbody")
    if scene_worldbody is not None:
        for item in scene_worldbody:
            if item.tag == "light":
                worldbody.append(copy.deepcopy(item))

    jump_starts = np.asarray(jump_starts, dtype=np.float64)
    jump_ends = jump_starts + float(jump_depth)
    track_start = -2.0
    track_end = float(jump_ends[-1] + 4.0)
    track_half_width = 1.6
    floor_thickness = 0.08

    # One continuous floor preserves the checker-grid alignment.  Raised
    # blocks rest on it; their collision geometry is independent of material.
    ET.SubElement(
        worldbody,
        "geom",
        name="jump_track_floor",
        type="box",
        pos=_fmt([0.5 * (track_start + track_end), 0.0, -0.5 * floor_thickness]),
        size=_fmt([
            0.5 * (track_end - track_start),
            track_half_width,
            0.5 * floor_thickness,
        ]),
        material="groundplane",
        friction="0.6 0.02 0.01",
        condim="3",
    )

    # BarrierTrack's Jump leaves a thin flat side margin.  Keep the same
    # broad obstacle rather than making an unrealistically narrow hurdle.
    obstacle_half_width = track_half_width - 0.12
    for index, (start, end) in enumerate(zip(jump_starts, jump_ends), start=1):
        ET.SubElement(
            worldbody,
            "geom",
            name="jump_block_{:02d}".format(index),
            type="box",
            pos=_fmt([0.5 * (start + end), 0.0, 0.5 * float(jump_height)]),
            size=_fmt([
                0.5 * float(jump_depth),
                obstacle_half_width,
                0.5 * float(jump_height),
            ]),
            rgba=".82 .34 .10 1",
            friction="0.6 0.02 0.01",
            condim="3",
        )

    ET.SubElement(
        worldbody,
        "light",
        name="jump_track_light",
        pos=_fmt([0.5 * (jump_starts[0] + jump_ends[-1]), 0.0, 4.0]),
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
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class JumpStudentMujoco(common.LeapStudentMujoco):
    """Shared depth runtime with Jump terrain terminology and builder."""

    def __init__(
        self,
        policy_path,
        metadata_path,
        robot_xml_path,
        scene_xml_path,
        jump_start,
        jump_depth,
        jump_height,
        command_velocity,
        device,
        num_jumps,
        jump_spacing,
        added_base_mass,
        show_depth,
        settle_duration,
    ):
        if jump_height <= 0.0:
            raise ValueError("--jump_height must be positive")
        super().__init__(
            policy_path=policy_path,
            metadata_path=metadata_path,
            xml_path=robot_xml_path,
            scene_path=scene_xml_path,
            gap_start=jump_start,
            gap_width=jump_depth,
            gap_depth=jump_height,
            command_velocity=command_velocity,
            device=device,
            num_gaps=num_jumps,
            gap_spacing=jump_spacing,
            added_base_mass=added_base_mass,
            show_depth=show_depth,
            model_builder=build_jump_model,
            settle_duration_s=settle_duration,
            prime_observation_history=True,
        )


def main():
    script_dir = Path(__file__).resolve().parent
    repository_root = script_dir.parents[2]
    robot_dir = repository_root / "legged_gym" / "resources" / "robots" / "go2"

    parser = argparse.ArgumentParser(
        description="Run an exported Go2 Jump depth student in MuJoCo."
    )
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--go2_xml", type=Path, default=robot_dir / "go2.xml")
    parser.add_argument("--scene_xml", type=Path, default=robot_dir / "scene.xml")
    parser.add_argument("--jump_start", type=float, default=2.4)
    parser.add_argument(
        "--jump_depth",
        type=float,
        default=0.20,
        help="Raised block extent along the forward x axis, in metres.",
    )
    parser.add_argument(
        "--jump_height",
        type=float,
        default=0.20,
        help="Raised block height above the floor, in metres.",
    )
    parser.add_argument("--num_jumps", type=int, default=1)
    parser.add_argument(
        "--jump_spacing",
        type=float,
        default=2.4,
        help="Start-to-start distance between consecutive Jump blocks.",
    )
    parser.add_argument("--command_velocity", type=float, default=1.65)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--added_base_mass", type=float, default=0.0)
    parser.add_argument(
        "--settle_duration",
        type=float,
        default=1.0,
        help=(
            "Seconds of default-pose PD settling before the learned policy "
            "takes control. Sensor histories are primed after settling."
        ),
    )
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--show_depth", action="store_true")
    parser.add_argument("--keep_viewer_open", action="store_true")
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args()

    policy_path = args.policy.expanduser().resolve()
    metadata_path = (
        args.metadata.expanduser().resolve()
        if args.metadata is not None
        else policy_path.with_suffix(".metadata.json")
    )
    robot_xml_path = args.go2_xml.expanduser().resolve()
    scene_xml_path = args.scene_xml.expanduser().resolve()
    for path in (policy_path, metadata_path, robot_xml_path, scene_xml_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.num_jumps < 1:
        raise ValueError("--num_jumps must be at least 1")
    if args.jump_depth <= 0.0:
        raise ValueError("--jump_depth must be positive")
    if args.num_jumps > 1 and args.jump_spacing <= args.jump_depth:
        raise ValueError("--jump_spacing must exceed --jump_depth")

    runtime = JumpStudentMujoco(
        policy_path=policy_path,
        metadata_path=metadata_path,
        robot_xml_path=robot_xml_path,
        scene_xml_path=scene_xml_path,
        jump_start=args.jump_start,
        jump_depth=args.jump_depth,
        jump_height=args.jump_height,
        command_velocity=args.command_velocity,
        device=args.device,
        num_jumps=args.num_jumps,
        jump_spacing=args.jump_spacing,
        added_base_mass=args.added_base_mass,
        show_depth=args.show_depth,
        settle_duration=args.settle_duration,
    )
    result = runtime.run(
        duration_s=args.duration,
        viewer=args.viewer,
        realtime=args.realtime,
        keep_viewer_open=args.keep_viewer_open,
        loop_after_success=args.loop,
    )
    # Retain the common fields for compatibility and add task-correct labels.
    result.update({
        "policy": str(policy_path),
        "metadata": str(metadata_path),
        "go2_xml": str(robot_xml_path),
        "scene_xml": str(scene_xml_path),
        "num_jumps": args.num_jumps,
        "jump_starts_m": runtime.gap_starts.tolist(),
        "jump_ends_m": runtime.gap_ends.tolist(),
        "jump_spacing_m": args.jump_spacing,
        "jump_depth_m": args.jump_depth,
        "jump_height_m": args.jump_height,
    })
    if result["reason"] == "passed_leap":
        result["reason"] = "passed_jump"
    elif result["reason"] == "passed_all_gaps":
        result["reason"] = "passed_all_jumps"
    print(json.dumps(result, indent=2))
    if args.summary is not None:
        summary_path = args.summary.expanduser().resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w") as file:
            json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
