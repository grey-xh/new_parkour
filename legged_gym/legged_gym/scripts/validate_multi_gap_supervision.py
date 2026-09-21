#!/usr/bin/env python3
"""Validate complete compact multi-Gap demonstration trajectories."""

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np


REQUIRED_AUX_FIELDS = (
    "base_pose_world",
    "base_pose_track",
    "base_height_gt",
    "contact_state_gt",
    "contact_count_gt",
    "airborne_gt",
    "between_gap_platform_gt",
    "ego_motion_gt",
    "ego_motion_valid",
    "gap_geometry_gt",
    "gap_valid_gt",
    "gap_future_gt",
    "gap_visible_gt",
    "depth_quality",
    "depth_is_new",
    "depth_frame_age",
    "depth_frame_id",
    "episode_step",
)
REQUIRED_TRAJECTORY_FIELDS = (
    "privileged_observations",
    "actions",
    "rewards",
    "dones",
)
CHUNK_RE = re.compile(r"^traj_(\d+)_(\d+)\.pickle$")


def find_dataset_root(path):
    path = path.expanduser().resolve()
    if (path / "metadata.json").is_file():
        return path
    candidates = sorted(
        (item.parent for item in path.rglob("metadata.json")),
        key=lambda item: item.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError("No metadata.json found below {}".format(path))
    return candidates[-1]


def trajectory_directories(dataset_root):
    directories = sorted(
        (path for path in dataset_root.glob("trajectory_*") if path.is_dir()),
        key=lambda path: int(path.name.split("_")[-1]),
    )
    if not directories:
        raise FileNotFoundError(
            "No trajectory directories found in {}".format(dataset_root)
        )
    return directories


def trajectory_chunk_paths(directory):
    chunks = []
    unexpected = []
    for path in directory.iterdir():
        if not path.is_file():
            continue
        match = CHUNK_RE.fullmatch(path.name)
        if match is None:
            unexpected.append(path.name)
            continue
        start, stop = map(int, match.groups())
        chunks.append((start, stop, path))
    if unexpected:
        raise ValueError(
            "{} contains unexpected files: {}".format(
                directory, sorted(unexpected)
            )
        )
    chunks.sort(key=lambda item: item[0])
    if not chunks:
        raise ValueError("{} contains no trajectory chunks".format(directory))
    expected_start = 0
    for start, stop, path in chunks:
        if start != expected_start or stop <= start:
            raise ValueError(
                "Non-contiguous chunk {}: expected start {}, got [{}, {})"
                .format(path, expected_start, start, stop)
            )
        expected_start = stop
    return chunks


def _propagate_xy(points, ego_motion):
    translation = ego_motion[..., None, None, :2]
    shifted = points - translation
    delta_yaw = ego_motion[..., 5]
    cos_yaw = np.cos(delta_yaw)[..., None, None]
    sin_yaw = np.sin(delta_yaw)[..., None, None]
    x = cos_yaw * shifted[..., 0] + sin_yaw * shifted[..., 1]
    y = -sin_yaw * shifted[..., 0] + cos_yaw * shifted[..., 1]
    return np.stack((x, y), axis=-1)


def gap_widths_and_spacings(geometry, valid):
    widths = geometry[..., 4][valid]
    adjacent_valid = valid[:, :-1] & valid[:, 1:]
    adjacent_delta = geometry[:, 1:, 0:2] - geometry[:, :-1, 2:4]
    spacings = np.linalg.norm(adjacent_delta, axis=-1)[adjacent_valid]
    return widths, spacings


def geometry_fingerprint(geometry, valid, decimals=4):
    """Return an ego-frame-invariant physical-course identity."""

    slot_count = geometry.shape[1]
    widths = []
    depths = []
    for slot in range(slot_count):
        mask = valid[:, slot]
        if not mask.any():
            raise ValueError("Cannot fingerprint a trajectory with an empty Gap slot")
        widths.append(float(np.median(geometry[mask, slot, 4])))
        depths.append(float(np.median(geometry[mask, slot, 5])))
    spacings = []
    for slot in range(slot_count - 1):
        mask = valid[:, slot] & valid[:, slot + 1]
        delta = (
            geometry[mask, slot + 1, 0:2]
            - geometry[mask, slot, 2:4]
        )
        spacings.append(float(np.median(np.linalg.norm(delta, axis=-1))))
    values = widths + spacings + depths
    return tuple(round(value, decimals) for value in values)


def fingerprint_text(fingerprint):
    return ",".join("{:.4f}".format(value) for value in fingerprint)


def obs_segments_shape(metadata, name):
    segments = metadata.get("obs_segments", {})
    if name not in segments:
        raise KeyError("metadata obs_segments has no {}".format(name))
    return segments[name]


def load_complete_trajectory(directory, metadata, required_aux_fields=None):
    chunks = trajectory_chunk_paths(directory)
    obs_segments = metadata.get("obs_segments", {})
    expected_obs = ["obs_" + name for name in obs_segments]
    if required_aux_fields is None:
        required_aux_fields = REQUIRED_AUX_FIELDS
    expected_fields = list(REQUIRED_TRAJECTORY_FIELDS) + expected_obs + [
        "aux_" + name for name in required_aux_fields
    ]
    accumulated = {name: [] for name in expected_fields}
    # DemonstrationSaver only starts emitting this optional transition field
    # after the first environment in the whole collection has terminated.
    # Earlier chunks are semantically all-false, while every retained
    # trajectory must still end in an explicit success=True frame.
    accumulated["successes"] = []
    for start, stop, path in chunks:
        with path.open("rb") as stream:
            data = pickle.load(stream)
        chunk_length = stop - start
        missing = [name for name in expected_fields if name not in data]
        if missing:
            raise KeyError("{} is missing {}".format(path, missing))
        for name, value in data.items():
            if not isinstance(value, np.ndarray):
                raise TypeError("{}:{} is not a numpy array".format(path, name))
            if value.ndim < 1 or value.shape[0] != chunk_length:
                raise ValueError(
                    "{}:{} has shape {}, expected first dimension {}"
                    .format(path, name, value.shape, chunk_length)
                )
            if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                raise ValueError("{}:{} contains NaN/Inf".format(path, name))
        for name in expected_fields:
            accumulated[name].append(data[name])
        accumulated["successes"].append(
            data.get(
                "successes",
                np.zeros(chunk_length, dtype=np.bool_),
            )
        )

    trajectory = {
        name: np.concatenate(parts, axis=0)
        for name, parts in accumulated.items()
    }
    return trajectory, len(chunks)


def _range_from_spec(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("{} range must contain [minimum, maximum]".format(name))
        lower, upper = map(float, value)
    else:
        lower = upper = float(value)
    if lower > upper:
        raise ValueError("{} minimum exceeds maximum".format(name))
    return lower, upper


def validate(dataset_root, max_trajectories=None, output=None):
    dataset_root = find_dataset_root(dataset_root)
    with (dataset_root / "metadata.json").open() as stream:
        metadata = json.load(stream)
    auxiliary = metadata.get("auxiliary_supervision", {})
    if not auxiliary.get("enabled", False):
        raise ValueError("Dataset does not enable auxiliary supervision")
    declared = auxiliary.get("fields", {})
    missing_metadata = [
        name for name in REQUIRED_AUX_FIELDS if name not in declared
    ]
    if missing_metadata:
        raise KeyError(
            "metadata.json is missing auxiliary fields: {}".format(
                missing_metadata
            )
        )

    required_aux_fields = list(REQUIRED_AUX_FIELDS)
    if "dynamics_config_gt" in declared:
        required_aux_fields.append("dynamics_config_gt")

    directories = trajectory_directories(dataset_root)
    all_directory_count = len(directories)
    if max_trajectories is not None:
        directories = directories[:max_trajectories]
    expected_slots = int(auxiliary.get("spec", {}).get("max_gap_slots", 0))
    if expected_slots < 1:
        raise ValueError("metadata has no valid max_gap_slots")
    spacing_spec = auxiliary.get("spec", {}).get("gap_spacing")
    if spacing_spec is None:
        raise ValueError("metadata has no gap_spacing specification")
    spacing_min, spacing_max = _range_from_spec(spacing_spec, "gap_spacing")
    width_spec = metadata.get("gap_width_range_m", [0.30, 0.50])
    width_min, width_max = _range_from_spec(width_spec, "gap_width")
    config = metadata.get("config", {})
    command_spec = (
        config.get("commands", {}).get("ranges", {}).get("lin_vel_x")
    )
    if command_spec is None:
        raise ValueError("metadata has no commands.ranges.lin_vel_x specification")
    command_min, command_max = _range_from_spec(command_spec, "lin_vel_x")
    command_scale = (
        config.get("normalization", {})
        .get("obs_scales", {})
        .get("commands", [1.0])[0]
    )
    command_scale = float(command_scale)
    if command_scale <= 0.0:
        raise ValueError("command observation scale must be positive")
    tolerance = 1.0e-4

    total_frames = 0
    chunk_count = 0
    propagation_errors = []
    all_widths = []
    all_spacings = []
    all_commands_x = []
    dynamics_configs = []
    depth_new_frames = 0
    successful_trajectories = 0
    failed_trajectories = 0
    depth_frame_transitions = 0
    depth_new_flag_mismatches = 0
    depth_age_negative_frames = 0
    geometry_groups = Counter()
    trajectory_lengths = []
    example_shapes = None

    for index, directory in enumerate(directories, 1):
        trajectory, chunks = load_complete_trajectory(
            directory, metadata, required_aux_fields
        )
        chunk_count += chunks
        frames = trajectory["actions"].shape[0]
        total_frames += frames
        trajectory_lengths.append(frames)

        if trajectory["actions"].shape[1:] != (12,):
            raise ValueError("{} has non-12D actions".format(directory))
        if trajectory["dones"].reshape(-1)[-1] != 1:
            raise ValueError("{} does not end with done=True".format(directory))
        if trajectory["dones"].reshape(-1)[:-1].any():
            raise ValueError("{} contains done=True before its final frame".format(directory))
        if trajectory["successes"].reshape(-1)[:-1].any():
            raise ValueError("{} contains success=True before its final frame".format(directory))
        terminal_success = bool(trajectory["successes"].reshape(-1)[-1])
        if bool(metadata.get("success_traj_only", False)) and not terminal_success:
            raise ValueError(
                "{} is a failed trajectory in a success-only dataset".format(
                    directory
                )
            )
        successful_trajectories += int(terminal_success)
        failed_trajectories += int(not terminal_success)

        depth_shape = tuple(obs_segments_shape(metadata, "forward_depth"))
        expected_depth_size = int(np.prod(depth_shape))
        stored_depth = trajectory["obs_forward_depth"]
        if stored_depth.shape[1:] != (expected_depth_size,):
            raise ValueError(
                "{} depth shape {} does not match metadata {}"
                .format(directory, stored_depth.shape[1:], depth_shape)
            )
        if stored_depth.dtype != np.uint8:
            raise ValueError("{} depth is not compressed uint8".format(directory))

        command_x = trajectory["obs_commands"][:, 0] / command_scale
        if (
            command_x.min() < command_min - tolerance
            or command_x.max() > command_max + tolerance
        ):
            raise ValueError(
                "{} command range [{:.4f}, {:.4f}] escapes [{:.4f}, {:.4f}]"
                .format(
                    directory, command_x.min(), command_x.max(),
                    command_min, command_max,
                )
            )
        all_commands_x.append(command_x)
        if "aux_dynamics_config_gt" in trajectory:
            dynamics = trajectory["aux_dynamics_config_gt"]
            if not np.allclose(dynamics, dynamics[0], rtol=0.0, atol=1.0e-6):
                raise ValueError(
                    "{} changes dynamics configuration within one episode".format(
                        directory
                    )
                )
            dynamics_configs.append(dynamics[0])

        geometry = trajectory["aux_gap_geometry_gt"]
        valid = trajectory["aux_gap_valid_gt"].astype(bool)
        if geometry.shape[1:] != (expected_slots, 7):
            raise ValueError(
                "{} geometry shape {} != ({}, 7)".format(
                    directory, geometry.shape[1:], expected_slots
                )
            )
        if valid.shape[1:] != (expected_slots,):
            raise ValueError("{} has invalid gap_valid shape".format(directory))
        if not valid.all():
            raise ValueError(
                "{} does not contain all {} physical Gaps".format(
                    directory, expected_slots
                )
            )
        edge_width = np.linalg.norm(
            geometry[..., 2:4] - geometry[..., 0:2], axis=-1
        )
        width_error = np.abs(edge_width - geometry[..., 4])[valid]
        if width_error.size and width_error.max() > 2.0e-4:
            raise ValueError(
                "{} has inconsistent Gap edge/width geometry".format(directory)
            )

        widths, spacings = gap_widths_and_spacings(geometry, valid)
        if widths.min() < width_min - tolerance or widths.max() > width_max + tolerance:
            raise ValueError(
                "{} width range [{:.4f}, {:.4f}] escapes [{:.4f}, {:.4f}]"
                .format(directory, widths.min(), widths.max(), width_min, width_max)
            )
        if (
            spacings.min() < spacing_min - tolerance
            or spacings.max() > spacing_max + tolerance
        ):
            raise ValueError(
                "{} spacing range [{:.4f}, {:.4f}] escapes [{:.4f}, {:.4f}]"
                .format(
                    directory, spacings.min(), spacings.max(),
                    spacing_min, spacing_max,
                )
            )
        all_widths.append(widths)
        all_spacings.append(spacings)
        fingerprint = geometry_fingerprint(geometry, valid)
        geometry_groups[fingerprint_text(fingerprint)] += 1

        episode_step = trajectory["aux_episode_step"].reshape(-1)
        if frames > 1 and not np.all(np.diff(episode_step) == 1):
            raise ValueError("{} has non-consecutive episode_step".format(directory))
        motion_valid = trajectory["aux_ego_motion_valid"].reshape(-1).astype(bool)
        if frames > 1:
            continuous = motion_valid[1:] & (episode_step[1:] == episode_step[:-1] + 1)
            previous_points = geometry[:-1, :, 0:4].reshape(
                frames - 1, expected_slots, 2, 2
            )
            predicted = _propagate_xy(
                previous_points, trajectory["aux_ego_motion_gt"][1:]
            )
            current_points = geometry[1:, :, 0:4].reshape(
                frames - 1, expected_slots, 2, 2
            )
            error = np.linalg.norm(predicted - current_points, axis=-1)
            if continuous.any():
                propagation_errors.append(error[continuous].reshape(-1))

        depth_new_frames += int(
            trajectory["aux_depth_is_new"].reshape(-1).astype(bool).sum()
        )
        frame_id = trajectory["aux_depth_frame_id"].reshape(-1)
        depth_is_new = trajectory["aux_depth_is_new"].reshape(-1).astype(bool)
        frame_age = trajectory["aux_depth_frame_age"].reshape(-1)
        if (np.diff(frame_id) < 0).any():
            raise ValueError("{} has decreasing depth_frame_id".format(directory))
        if (np.diff(frame_id) > 1).any():
            raise ValueError("{} skips depth_frame_id values".format(directory))
        if (frame_age < 0.0).any():
            depth_age_negative_frames += int((frame_age < 0.0).sum())
        if frames > 1:
            frame_changed = np.diff(frame_id) == 1
            depth_frame_transitions += int(frame_changed.sum())
            depth_new_flag_mismatches += int(
                np.count_nonzero(depth_is_new[1:] != frame_changed)
            )
        if example_shapes is None:
            example_shapes = {
                name: list(trajectory["aux_" + name].shape[1:])
                for name in required_aux_fields
            }
        if index % 250 == 0 or index == len(directories):
            print(
                "[VALIDATE] trajectories={}/{} frames={}".format(
                    index, len(directories), total_frames
                ),
                flush=True,
            )

    if not propagation_errors:
        raise ValueError("No continuous valid ego-motion pairs found")
    widths = np.concatenate(all_widths)
    spacings = np.concatenate(all_spacings)
    commands_x = np.concatenate(all_commands_x)
    propagation = np.concatenate(propagation_errors)
    dynamics = (
        np.stack(dynamics_configs)
        if dynamics_configs
        else np.empty((0, 0), dtype=np.float32)
    )
    full_audit = max_trajectories is None
    if full_audit:
        metadata_trajectories = int(metadata.get("total_trajectories", -1))
        metadata_timesteps = int(metadata.get("total_timesteps", -1))
        if metadata_trajectories != all_directory_count:
            raise ValueError(
                "metadata total_trajectories {} != directories {}".format(
                    metadata_trajectories, all_directory_count
                )
            )
        # CleanSuccessDemonstrationSaver declares retained/outcome counts;
        # the generic DaggerSaver predates those optional fields.  Whenever a
        # collector declares them they remain hard invariants, while legacy
        # DAgger datasets derive the same counts from terminal flags below.
        if "retained_complete_trajectories" in metadata:
            metadata_retained = int(
                metadata["retained_complete_trajectories"]
            )
            if metadata_retained != all_directory_count:
                raise ValueError(
                    "metadata retained trajectories {} != directories {}"
                    .format(metadata_retained, all_directory_count)
                )
        if metadata_timesteps != total_frames:
            raise ValueError(
                "metadata total_timesteps {} != audited frames {}".format(
                    metadata_timesteps, total_frames
                )
            )
        if "successful_trajectories" in metadata:
            declared_successes = int(metadata["successful_trajectories"])
            if declared_successes != successful_trajectories:
                raise ValueError(
                    "metadata successful_trajectories {} != audited {}"
                    .format(declared_successes, successful_trajectories)
                )
        if "failed_trajectories" in metadata:
            declared_failures = int(metadata["failed_trajectories"])
            if declared_failures != failed_trajectories:
                raise ValueError(
                    "metadata failed_trajectories {} != audited {}".format(
                        declared_failures, failed_trajectories
                    )
                )

    if depth_age_negative_frames:
        raise ValueError(
            "depth_frame_age is negative in {} frames".format(
                depth_age_negative_frames
            )
        )
    if depth_new_flag_mismatches:
        raise ValueError(
            "depth_is_new disagrees with depth_frame_id in {} transitions".format(
                depth_new_flag_mismatches
            )
        )

    dagger_provenance = metadata.get("dagger_provenance")
    if dagger_provenance is not None:
        required_provenance = (
            "student_checkpoint_path",
            "teacher_checkpoint_path",
            "execution_action_source",
            "label_action_source",
            "failed_trajectories_retained",
            "seed",
        )
        missing = [
            name
            for name in required_provenance
            if dagger_provenance.get(name) in (None, "")
        ]
        if missing:
            raise ValueError(
                "DAgger provenance is missing required fields: {}".format(
                    ", ".join(missing)
                )
            )
        if not bool(dagger_provenance["failed_trajectories_retained"]):
            raise ValueError(
                "DAgger dataset does not declare retention of failed trajectories"
            )

    result = {
        "dataset": str(dataset_root),
        "full_audit": full_audit,
        "trajectories_checked": len(directories),
        "trajectory_directories": all_directory_count,
        "chunks_checked": chunk_count,
        "frames_checked": total_frames,
        "trajectory_length_min": int(min(trajectory_lengths)),
        "trajectory_length_max": int(max(trajectory_lengths)),
        "continuous_pairs": int(sum(len(item) for item in propagation_errors)),
        "gap_propagation_mean_error_m": float(propagation.mean()),
        "gap_propagation_p95_error_m": float(np.quantile(propagation, 0.95)),
        "gap_propagation_max_error_m": float(propagation.max()),
        "gap_width_expected_range_m": [width_min, width_max],
        "gap_width_min_m": float(widths.min()),
        "gap_width_max_m": float(widths.max()),
        "gap_spacing_expected_range_m": [spacing_min, spacing_max],
        "gap_spacing_min_m": float(spacings.min()),
        "gap_spacing_max_m": float(spacings.max()),
        "compact_spacing_fraction_le_0_50_m": float(
            np.mean(spacings <= 0.50 + tolerance)
        ),
        "command_velocity_expected_range_mps": [command_min, command_max],
        "command_velocity_min_mps": float(commands_x.min()),
        "command_velocity_max_mps": float(commands_x.max()),
        "unique_command_velocities_1e-4": int(
            len(np.unique(np.round(commands_x, decimals=4)))
        ),
        "depth_new_frame_ratio": float(depth_new_frames / total_frames),
        "depth_frame_transitions": depth_frame_transitions,
        "depth_new_flag_mismatches": depth_new_flag_mismatches,
        "successful_trajectories": successful_trajectories,
        "failed_trajectories": failed_trajectories,
        "geometry_group_count": len(geometry_groups),
        "geometry_group_trajectory_counts": dict(sorted(geometry_groups.items())),
        "dynamics_configuration_count": int(len(dynamics_configs)),
        "unique_dynamics_configurations_1e-4": int(
            len(np.unique(np.round(dynamics, decimals=4), axis=0))
            if dynamics.size else 0
        ),
        "dynamics_normalized_min": (
            dynamics.min(axis=0).tolist() if dynamics.size else []
        ),
        "dynamics_normalized_max": (
            dynamics.max(axis=0).tolist() if dynamics.size else []
        ),
        "auxiliary_shapes": example_shapes,
        "finite_numeric_fields": True,
        "all_trajectories_terminal_done": True,
        "all_success_flags_terminal_only": True,
        "dagger_provenance": dagger_provenance,
        "validation_pass": True,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if output is not None:
        output = output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
        print("[VALIDATE] report={}".format(output))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--max_trajectories",
        "--max_files",
        dest="max_trajectories",
        type=int,
        default=None,
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    validate(args.dataset, args.max_trajectories, args.output)


if __name__ == "__main__":
    main()
