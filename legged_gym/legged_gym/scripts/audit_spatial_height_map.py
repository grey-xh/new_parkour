#!/usr/bin/env python3
"""Audit capture-time 21x11 height-raster prediction on offline frames."""

import argparse
import glob
import json
import os
import pickle
import random

import numpy as np
import torch

from rsl_rl.modules import MultiGapStudentPolicy


def size(shape):
    result = 1
    for value in shape:
        result *= value
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--num-trajectories", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    policy_config = dict(config["policy"])
    obs_segments = metadata["obs_segments"]
    privileged = config["algorithm"]["teacher_policy"]["obs_segments"]
    policy_config.update(
        num_actor_obs=sum(size(v) for v in obs_segments.values()),
        num_critic_obs=sum(size(v) for v in privileged.values()),
        num_actions=config["env"]["num_actions"],
        obs_segments=obs_segments,
        privileged_obs_segments=privileged,
    )
    device = torch.device(args.device)
    policy = MultiGapStudentPolicy(**policy_config).to(device).eval()
    checkpoint_path = os.path.join(args.run_dir, f"model_{args.checkpoint}.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])

    paths = sorted(glob.glob(os.path.join(args.dataset_dir, "trajectory_*")))
    random.Random(args.seed).shuffle(paths)
    images, targets, base_heights = [], [], []
    trajectories = 0
    height_slice = privileged["height_measurements"]
    # Dataset privileged observations follow the ordered metadata segments.
    start = 0
    for name, shape in privileged.items():
        if name == "height_measurements":
            break
        start += size(shape)
    stop = start + size(height_slice)
    for trajectory_dir in paths[:args.num_trajectories]:
        chunks = []
        for path in glob.glob(os.path.join(trajectory_dir, "traj_*.pickle")):
            chunks.append((int(os.path.basename(path).split("_")[1]), path))
        if not chunks:
            continue
        trajectories += 1
        records = []
        for _, path in sorted(chunks):
            with open(path, "rb") as stream:
                records.append(pickle.load(stream))
        depth = np.concatenate([x["obs_forward_depth"] for x in records])
        is_new = np.concatenate([x["aux_depth_is_new"] for x in records])[:, 0].astype(bool)
        age = np.concatenate([x["aux_depth_frame_age"] for x in records])[:, 0]
        base_height = np.concatenate(
            [x["aux_base_height_gt"] for x in records]
        )[:, 0]
        critic = np.concatenate([x["privileged_observations"] for x in records])
        capture = np.maximum(
            np.arange(len(is_new)) - np.rint(age / 0.02).astype(np.int64), 0
        )
        images.append(depth[is_new].astype(np.float32) / 255.0)
        targets.append(critic[capture[is_new], start:stop].astype(np.float32))
        base_heights.append(base_height[capture[is_new]].astype(np.float32))
    images = np.concatenate(images)
    targets = torch.from_numpy(np.concatenate(targets))
    base_heights = torch.from_numpy(np.concatenate(base_heights))

    predictions, confidences = [], []
    with torch.inference_mode():
        for begin in range(0, len(images), args.batch_size):
            image = torch.from_numpy(images[begin:begin + args.batch_size]).to(device)
            spatial = policy.encoders[0].conv(image.reshape(-1, 1, 48, 64))
            raw = policy.visual_height_spatial_raster_head(spatial).flatten(
                start_dim=-2
            )
            confidences.append(torch.sigmoid(raw[:, 0]).cpu())
            predictions.append(torch.nn.functional.softplus(raw[:, 1]).cpu())
    confidence = torch.cat(confidences)
    depth = torch.cat(predictions)
    baseline = (
        base_heights.unsqueeze(-1) + policy.height_measurements_offset
    ).clamp(-1.0, 1.0) * policy.height_measurements_scale
    target_residual = (targets - baseline).clamp_min(0.0)
    positive = target_residual > 0.25
    flat_frame = ~positive.any(dim=-1)
    print("checkpoint:", checkpoint_path)
    print("trajectories:", trajectories)
    print("new_depth_frames:", len(images))
    print("positive_cells:", int(positive.sum()))
    print("flat_frames:", int(flat_frame.sum()))
    for threshold in (0.3, 0.5, 0.7, 0.8):
        active = confidence > threshold
        true_positive = active & positive
        precision = true_positive.sum() / active.sum().clamp_min(1)
        recall = true_positive.sum() / positive.sum().clamp_min(1)
        flat_fp = active[flat_frame].float().mean()
        masked = active.float() * depth
        mae = (masked - target_residual).abs().mean()
        print(
            f"threshold={threshold:.1f} precision={precision:.6f} "
            f"recall={recall:.6f} flat_fp_rate={flat_fp:.6f} "
            f"raster_mae_normalized={mae:.6f} raster_mae_m={mae / 5.0:.6f}"
        )


if __name__ == "__main__":
    main()
