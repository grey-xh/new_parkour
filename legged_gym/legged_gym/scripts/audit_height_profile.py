#!/usr/bin/env python3
"""Audit the capture-time spatial height-profile detector.

The audit deliberately bypasses recurrent state, actor actions, and temporal
fusion.  It measures whether a newly delivered depth image identifies the
forward height-scan rows occupied by a visible Gap at image capture time.
"""

import argparse
import glob
import json
import os
import pickle
import random

import numpy as np
import torch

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
    return MultiGapStudentPolicy(**policy_config).to(device).eval()


def load_frames(dataset_dir, num_trajectories, seed):
    paths = sorted(glob.glob(os.path.join(dataset_dir, "trajectory_*")))
    rng = random.Random(seed)
    rng.shuffle(paths)
    depths, geometries, visible_masks = [], [], []
    trajectory_count = 0
    for trajectory_dir in paths[:num_trajectories]:
        chunks = []
        for path in glob.glob(os.path.join(trajectory_dir, "traj_*.pickle")):
            chunks.append((int(os.path.basename(path).split("_")[1]), path))
        if not chunks:
            continue
        trajectory_count += 1
        trajectory_data = []
        for _, path in sorted(chunks):
            with open(path, "rb") as stream:
                trajectory_data.append(pickle.load(stream))
        keys = (
            "obs_forward_depth",
            "aux_depth_is_new",
            "aux_depth_frame_age",
            "aux_gap_geometry_gt",
            "aux_gap_valid_gt",
            "aux_gap_visible_gt",
        )
        data = {
            key: np.concatenate([chunk[key] for chunk in trajectory_data])
            for key in keys
        }
        is_new = data["aux_depth_is_new"][:, 0].astype(bool)
        if not is_new.any():
            continue
        age_steps = np.rint(data["aux_depth_frame_age"][:, 0] / 0.02).astype(
            np.int64
        )
        capture_time = np.maximum(np.arange(len(is_new)) - age_steps, 0)
        label_time = capture_time[is_new]
        depths.append(data["obs_forward_depth"][is_new].astype(np.float32) / 255.0)
        geometries.append(data["aux_gap_geometry_gt"][label_time].astype(np.float32))
        visible_masks.append(
            data["aux_gap_visible_gt"][label_time].astype(bool)
            & data["aux_gap_valid_gt"][label_time].astype(bool)
        )
    if not depths:
        raise RuntimeError("No new depth frames found")
    return (
        np.concatenate(depths),
        np.concatenate(geometries),
        np.concatenate(visible_masks),
        trajectory_count,
    )


def main():
    args = parse_args()
    with open(os.path.join(args.run_dir, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    device = torch.device(args.device)
    policy = build_policy(config, metadata, device)
    checkpoint_path = os.path.join(args.run_dir, "model_{}.pt".format(args.checkpoint))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])

    depth, geometry, visible, trajectory_count = load_frames(
        args.dataset_dir, args.num_trajectories, args.seed
    )
    confidence, predicted_depth = [], []
    with torch.inference_mode():
        for start in range(0, len(depth), args.batch_size):
            image = torch.from_numpy(depth[start:start + args.batch_size]).to(device)
            spatial = policy.encoders[0].conv(image.reshape(-1, 1, 48, 64))
            raw = policy.visual_height_spatial_profile_head(
                spatial.flatten(start_dim=1)
            ).reshape(-1, 2, 21)
            confidence.append(torch.sigmoid(raw[:, 0]).cpu())
            predicted_depth.append(torch.nn.functional.softplus(raw[:, 1]).cpu())
    confidence = torch.cat(confidence)
    predicted_depth = torch.cat(predicted_depth)

    geometry = torch.from_numpy(geometry)
    visible = torch.from_numpy(visible)
    nearest_key = torch.where(
        visible,
        geometry[..., 0],
        torch.full_like(geometry[..., 0], torch.inf),
    )
    nearest_slot = nearest_key.argmin(dim=-1)
    visible = (
        visible
        & torch.nn.functional.one_hot(
            nearest_slot, num_classes=geometry.shape[-2]
        ).bool()
        & visible.any(dim=-1, keepdim=True)
    )
    grid_x = policy.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0].cpu()
    lower = torch.minimum(geometry[..., 0], geometry[..., 2]).unsqueeze(-1)
    upper = torch.maximum(geometry[..., 0], geometry[..., 2]).unsqueeze(-1)
    inside = visible.unsqueeze(-1) & (grid_x >= lower) & (grid_x <= upper)
    positive = inside.any(dim=-2)
    target_depth = (
        inside.float() * geometry[..., 5].unsqueeze(-1)
        * policy.height_measurements_scale
    ).amax(dim=-2)
    flat_frame = ~positive.any(dim=-1)

    print("checkpoint:", checkpoint_path)
    print("trajectories:", trajectory_count)
    print("new_depth_frames:", len(depth))
    print("positive_rows:", int(positive.sum()))
    print("flat_frames:", int(flat_frame.sum()))
    print("positive_confidence_mean:", float(confidence[positive].mean()))
    print("negative_confidence_mean:", float(confidence[~positive].mean()))
    for threshold in (0.3, 0.5, 0.7, 0.8):
        predicted = confidence > threshold
        true_positive = predicted & positive
        precision = true_positive.sum() / predicted.sum().clamp_min(1)
        recall = true_positive.sum() / positive.sum().clamp_min(1)
        flat_false_positive = predicted[flat_frame].float().mean()
        edge_error = []
        for index in range(len(positive)):
            target_index = torch.where(positive[index])[0]
            predicted_index = torch.where(predicted[index])[0]
            if len(target_index) and len(predicted_index):
                edge_error.extend((
                    abs(float(grid_x[predicted_index[0]] - grid_x[target_index[0]])),
                    abs(float(grid_x[predicted_index[-1]] - grid_x[target_index[-1]])),
                ))
        edge_mae = float(np.mean(edge_error)) if edge_error else float("nan")
        print(
            "threshold={:.1f} precision={:.6f} recall={:.6f} "
            "flat_fp_rate={:.6f} edge_mae={:.6f}".format(
                threshold, precision, recall, flat_false_positive, edge_mae
            )
        )
    depth_mae = (predicted_depth[positive] - target_depth[positive]).abs().mean()
    print("positive_depth_mae_normalized:", float(depth_mae))
    print("positive_depth_mae_m:", float(depth_mae / policy.height_measurements_scale))


if __name__ == "__main__":
    main()
