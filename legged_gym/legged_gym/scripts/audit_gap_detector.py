#!/usr/bin/env python3
"""Audit the spatial Gap detector on complete offline trajectories.

This intentionally bypasses the recurrent actor, temporal memory, and gate. It
answers one narrow question: on a genuinely new delivered depth frame, can the
visual detector recover the Gap geometry used by the analytic terrain bridge?
"""

import argparse
import glob
import json
import os
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F

from rsl_rl.modules import MultiGapStudentPolicy


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--num-trajectories", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--target-time", choices=("current", "capture"), default="current"
    )
    return parser.parse_args()


def segment_size(shape):
    size = 1
    for value in shape:
        size *= value
    return size


def build_policy(config, metadata, device):
    policy_config = dict(config["policy"])
    obs_segments = metadata["obs_segments"]
    privileged_segments = config["algorithm"]["teacher_policy"]["obs_segments"]
    policy_config.update(
        num_actor_obs=sum(segment_size(v) for v in obs_segments.values()),
        num_critic_obs=sum(segment_size(v) for v in privileged_segments.values()),
        num_actions=config["env"]["num_actions"],
        obs_segments=obs_segments,
        privileged_obs_segments=privileged_segments,
    )
    policy = MultiGapStudentPolicy(**policy_config).to(device).eval()
    return policy


def load_frames(dataset_dir, num_trajectories, seed, target_time):
    trajectory_dirs = sorted(glob.glob(os.path.join(dataset_dir, "trajectory_*")))
    rng = random.Random(seed)
    rng.shuffle(trajectory_dirs)
    trajectory_dirs = trajectory_dirs[:num_trajectories]

    depths = []
    geometries = []
    active_masks = []
    trajectory_count = 0
    for trajectory_dir in trajectory_dirs:
        chunks = []
        for path in glob.glob(os.path.join(trajectory_dir, "traj_*.pickle")):
            start = int(os.path.basename(path).split("_")[1])
            chunks.append((start, path))
        if not chunks:
            continue
        trajectory_count += 1
        trajectory_data = []
        for _, path in sorted(chunks):
            with open(path, "rb") as stream:
                trajectory_data.append(pickle.load(stream))
        keys = (
            "obs_forward_depth", "aux_depth_is_new", "aux_depth_frame_age",
            "aux_gap_geometry_gt", "aux_gap_valid_gt", "aux_gap_future_gt",
            "aux_gap_visible_gt",
        )
        data = {
            key: np.concatenate([chunk[key] for chunk in trajectory_data])
            for key in keys
        }
        is_new = data["aux_depth_is_new"][:, 0].astype(bool)
        selected_time = np.arange(len(is_new))
        if target_time == "capture":
            age_steps = np.rint(
                data["aux_depth_frame_age"][:, 0] / 0.02
            ).astype(np.int64)
            selected_time = np.maximum(selected_time - age_steps, 0)
        if is_new.any():
            depth = data["obs_forward_depth"][is_new].astype(np.float32) / 255.0
            label_time = selected_time[is_new]
            geometry = data["aux_gap_geometry_gt"][label_time].astype(np.float32)
            valid = data["aux_gap_valid_gt"][label_time].astype(bool)
            if target_time == "capture":
                active = valid & data["aux_gap_visible_gt"][label_time].astype(bool)
            else:
                future = data["aux_gap_future_gt"][label_time].astype(bool)
                active = valid & future
            active &= geometry[..., 0] <= 1.5
            active &= geometry[..., 2] >= -0.5
            sort_key = np.where(active, geometry[..., 0], np.inf)
            order = np.argsort(sort_key, axis=-1)
            geometry = np.take_along_axis(geometry, order[..., None], axis=-2)
            active = np.take_along_axis(active, order, axis=-1)
            depths.append(depth)
            geometries.append(geometry)
            active_masks.append(active)

    if not depths:
        raise RuntimeError("No new depth frames found")
    return (
        np.concatenate(depths),
        np.concatenate(geometries),
        np.concatenate(active_masks),
        trajectory_count,
    )


def decode(raw, slots):
    raw = raw.reshape(-1, slots, 8)
    geometry = torch.cat(
        (
            raw[..., :4],
            F.softplus(raw[..., 4:6]),
            torch.pi * torch.tanh(raw[..., 6:7]),
        ),
        dim=-1,
    )
    confidence = torch.sigmoid(raw[..., 7])
    return geometry, confidence


def main():
    args = parse_args()
    with open(os.path.join(args.run_dir, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)

    device = torch.device(args.device)
    policy = build_policy(config, metadata, device)
    checkpoint_path = os.path.join(
        args.run_dir, "model_{}.pt".format(args.checkpoint)
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])

    depth, target_geometry, target_active, trajectory_count = load_frames(
        args.dataset_dir, args.num_trajectories, args.seed, args.target_time
    )
    predictions = []
    confidences = []
    with torch.inference_mode():
        for start in range(0, len(depth), args.batch_size):
            image = torch.from_numpy(depth[start:start + args.batch_size]).to(device)
            image = image.reshape(-1, 1, 48, 64)
            spatial = policy.encoders[0].conv(image)
            raw = policy.visual_gap_spatial_head(spatial.flatten(start_dim=1))
            geometry, confidence = decode(raw, policy.max_gap_slots)
            predictions.append(geometry.cpu())
            confidences.append(confidence.cpu())

    prediction = torch.cat(predictions)
    confidence = torch.cat(confidences)
    target_geometry = torch.from_numpy(target_geometry)
    target_active = torch.from_numpy(target_active)
    absolute_error = (prediction - target_geometry).abs()

    print("checkpoint:", checkpoint_path)
    print("target_time:", args.target_time)
    print("trajectories:", trajectory_count)
    print("new_depth_frames:", len(depth))
    print("active_slots:", int(target_active.sum()))
    positive_confidence = confidence[target_active]
    negative_confidence = confidence[~target_active]
    print("positive_confidence_mean:", float(positive_confidence.mean()))
    print("negative_confidence_mean:", float(negative_confidence.mean()))
    for threshold in (0.3, 0.5, 0.8):
        predicted_active = confidence > threshold
        true_positive = predicted_active & target_active
        precision = true_positive.sum() / predicted_active.sum().clamp_min(1)
        recall = true_positive.sum() / target_active.sum().clamp_min(1)
        print(
            "threshold={:.1f} precision={:.6f} recall={:.6f} predicted={}".format(
                threshold, precision, recall, int(predicted_active.sum())
            )
        )

    field_names = (
        "near_x", "near_y", "far_x", "far_y", "width", "depth", "heading"
    )
    active_error = absolute_error[target_active]
    print("geometry_mae:", float(active_error.mean()))
    for index, name in enumerate(field_names):
        print("{}_mae: {}".format(name, float(active_error[:, index].mean())))
    first_slot = target_active[:, 0]
    print(
        "first_slot_near_x_mae:",
        float(absolute_error[first_slot, 0, 0].mean()),
    )
    for lower, upper in ((-0.5, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 1.5)):
        distance_mask = target_active & (target_geometry[..., 0] >= lower)
        distance_mask &= target_geometry[..., 0] < upper
        if distance_mask.any():
            print(
                "near_x_mae_[{:.1f},{:.1f}): {} ({})".format(
                    lower,
                    upper,
                    float(absolute_error[..., 0][distance_mask].mean()),
                    int(distance_mask.sum()),
                )
            )


if __name__ == "__main__":
    main()
