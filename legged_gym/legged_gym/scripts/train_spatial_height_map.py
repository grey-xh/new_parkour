#!/usr/bin/env python3
"""Train the capture-time spatial height raster on genuinely new frames only."""

import argparse
import glob
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rsl_rl.modules import MultiGapStudentPolicy


def segment_size(shape):
    result = 1
    for value in shape:
        result *= value
    return result


def build_policy(config, metadata, device):
    policy_config = dict(config["policy"])
    policy_config.update(
        use_spatial_visual_height_bridge=False,
        use_spatial_visual_height_row_bridge=True,
        use_spatial_visual_height_profile_bridge=False,
        use_visual_height_bridge=True,
        visual_height_frame_age=0.11,
    )
    obs_segments = metadata["obs_segments"]
    privileged = config["algorithm"]["teacher_policy"]["obs_segments"]
    policy_config.update(
        num_actor_obs=sum(segment_size(v) for v in obs_segments.values()),
        num_critic_obs=sum(segment_size(v) for v in privileged.values()),
        num_actions=config["env"]["num_actions"],
        obs_segments=obs_segments,
        privileged_obs_segments=privileged,
    )
    return MultiGapStudentPolicy(**policy_config).to(device)


def height_slice(privileged_segments):
    start = 0
    for name, shape in privileged_segments.items():
        if name == "height_measurements":
            return slice(start, start + segment_size(shape))
        start += segment_size(shape)
    raise KeyError("height_measurements missing from privileged segments")


def load_split(trajectory_dirs, privileged_segments):
    """Load capture-aligned images and the nearest observable future Gap.

    The older version used the complete privileged 21x11 scan as a visual
    target.  That scan contains terrain behind the camera and downstream Gaps
    hidden by the intervening platform.  Asking a single image to reproduce it
    leaks the temporal-memory target into the visual detector and makes a
    passed Gap reappear as a downstream Gap.  Keep the privileged scan only for
    diagnostics and supervise one capture-time, forward Gap instead.
    """
    scan_slice = height_slice(privileged_segments)
    images, scans, base_heights = [], [], []
    gap_geometry, gap_valid, gap_future = [], [], []
    for trajectory_dir in trajectory_dirs:
        chunks = []
        for path in glob.glob(os.path.join(trajectory_dir, "traj_*.pickle")):
            chunks.append((int(os.path.basename(path).split("_")[1]), path))
        if not chunks:
            continue
        records = []
        for _, path in sorted(chunks):
            with open(path, "rb") as stream:
                records.append(pickle.load(stream))
        is_new = np.concatenate(
            [item["aux_depth_is_new"] for item in records]
        )[:, 0].astype(bool)
        if not is_new.any():
            continue
        age = np.concatenate(
            [item["aux_depth_frame_age"] for item in records]
        )[:, 0]
        capture = np.maximum(
            np.arange(len(is_new)) - np.rint(age / 0.02).astype(np.int64), 0
        )
        critic = np.concatenate(
            [item["privileged_observations"] for item in records]
        )
        base = np.concatenate(
            [item["aux_base_height_gt"] for item in records]
        )[:, 0]
        geometry = np.concatenate(
            [item["aux_gap_geometry_gt"] for item in records]
        )
        valid = np.concatenate(
            [item["aux_gap_valid_gt"] for item in records]
        ).astype(bool)
        future = np.concatenate(
            [item["aux_gap_future_gt"] for item in records]
        ).astype(bool)
        capture_new = capture[is_new]
        images.append(np.concatenate(
            [item["obs_forward_depth"] for item in records]
        )[is_new])
        scans.append(critic[capture_new, scan_slice].astype(np.float16))
        base_heights.append(base[capture_new].astype(np.float16))
        gap_geometry.append(geometry[capture_new].astype(np.float16))
        gap_valid.append(valid[capture_new])
        gap_future.append(future[capture_new])
    return (
        np.concatenate(images),
        np.concatenate(scans),
        np.concatenate(base_heights),
        np.concatenate(gap_geometry),
        np.concatenate(gap_valid),
        np.concatenate(gap_future),
    )


def make_target(arrays, indices, policy, device, min_near_x, max_near_x):
    """Build a single-object row target in the camera's useful front range."""
    _, _, _, geometry_array, valid_array, future_array = arrays
    geometry = torch.from_numpy(geometry_array[indices]).to(
        device=device, dtype=torch.float32
    )
    valid = torch.from_numpy(valid_array[indices]).to(device=device).bool()
    future = torch.from_numpy(future_array[indices]).to(device=device).bool()
    near = geometry[..., 0]
    far = geometry[..., 2]
    eligible = (
        valid & future & (near >= min_near_x) & (near <= max_near_x)
        & (far > near)
    )
    nearest_key = torch.where(
        eligible, near, torch.full_like(near, torch.inf)
    )
    nearest_slot = nearest_key.argmin(dim=-1)
    selected = torch.gather(
        geometry, 1,
        nearest_slot[:, None, None].expand(-1, 1, geometry.shape[-1]),
    ).squeeze(1)
    has_gap = eligible.any(dim=-1)
    grid_x = policy.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0]
    positive = (
        has_gap.unsqueeze(-1)
        & (grid_x.unsqueeze(0) >= selected[:, 0:1])
        & (grid_x.unsqueeze(0) <= selected[:, 2:3])
    )
    target_depth = (
        selected[:, 5:6] * policy.height_measurements_scale
        * positive.to(selected.dtype)
    )
    edges = torch.stack((selected[:, 0], selected[:, 2]), dim=-1)
    return target_depth, positive, has_gap, edges, selected[:, 5]


def boundary_loss(logits, has_gap, target_edges, grid_x):
    """Regress interval transitions so pixel F1 cannot hide a late near edge."""
    probability = torch.sigmoid(logits)
    previous = F.pad(probability[:, :-1], (1, 0))
    following = F.pad(probability[:, 1:], (0, 1))
    near_transition = probability * (1.0 - previous)
    far_transition = probability * (1.0 - following)
    predicted_near = (
        near_transition * grid_x.unsqueeze(0)
    ).sum(dim=-1) / near_transition.sum(dim=-1).clamp_min(1.0e-4)
    predicted_far = (
        far_transition * grid_x.unsqueeze(0)
    ).sum(dim=-1) / far_transition.sum(dim=-1).clamp_min(1.0e-4)
    error = F.smooth_l1_loss(
        torch.stack((predicted_near, predicted_far), dim=-1),
        target_edges,
        reduction="none",
        beta=0.1,
    ).mean(dim=-1)
    return error[has_gap].mean() if has_gap.any() else logits.sum() * 0.0


def predict(policy, images):
    spatial = policy.encoders[0].conv(images.reshape(-1, 1, 48, 64))
    raw = policy.visual_height_spatial_row_head(
        spatial.mean(dim=-1).flatten(start_dim=1)
    )
    logits = raw[:, :21]
    depth = F.softplus(raw[:, 21:])
    return logits, depth


def batch_indices(length, batch_size, generator):
    order = torch.randperm(length, generator=generator)
    for start in range(0, length, batch_size):
        yield order[start:start + batch_size]


@torch.no_grad()
def evaluate(policy, arrays, batch_size, device):
    images = arrays[0]
    all_logits, all_depth, all_target, all_positive = [], [], [], []
    all_has_gap, all_edges = [], []
    policy.eval()
    for start in range(0, len(images), batch_size):
        indices = np.arange(start, min(start + batch_size, len(images)))
        image = torch.from_numpy(images[start:start + batch_size]).to(
            device=device, dtype=torch.float32
        ) / 255.0
        target, positive, has_gap, edges, _ = make_target(
            arrays, indices, policy, device,
            policy.visual_height_write_min_x,
            policy.visual_gap_write_max_near_x,
        )
        logits, depth = predict(policy, image)
        all_logits.append(logits.cpu())
        all_depth.append(depth.cpu())
        all_target.append(target.cpu())
        all_positive.append(positive.cpu())
        all_has_gap.append(has_gap.cpu())
        all_edges.append(edges.cpu())
    confidence = torch.sigmoid(torch.cat(all_logits))
    depth = torch.cat(all_depth)
    target = torch.cat(all_target)
    positive = torch.cat(all_positive)
    has_gap = torch.cat(all_has_gap)
    edges = torch.cat(all_edges)
    flat = ~has_gap
    grid_x = policy.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0].cpu()
    candidates = []
    for threshold in torch.linspace(0.1, 0.9, 33):
        active = confidence > threshold
        true_positive = (active & positive).sum().float()
        precision = true_positive / active.sum().clamp_min(1)
        recall = true_positive / positive.sum().clamp_min(1)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1.0e-8)
        flat_fp = active[flat].any(dim=-1).float().mean() \
            if flat.any() else torch.tensor(0.0)
        raster_mae = (active.float() * depth - target).abs().mean()
        both = has_gap & active.any(dim=-1)
        if both.any():
            row_index = torch.arange(21).unsqueeze(0)
            near_index = torch.where(
                active, row_index, torch.full_like(row_index, 21)
            ).amin(dim=-1).clamp_max(20)
            far_index = torch.where(
                active, row_index, torch.full_like(row_index, -1)
            ).amax(dim=-1).clamp_min(0)
            near_mae = (grid_x[near_index[both]] - edges[both, 0]).abs().mean()
            far_mae = (grid_x[far_index[both]] - edges[both, 1]).abs().mean()
        else:
            near_mae = far_mae = torch.tensor(2.0)
        miss_rate = (has_gap & ~active.any(dim=-1)).float().sum() \
            / has_gap.float().sum().clamp_min(1)
        # Closed-loop timing prioritizes edges and whole-frame false alarms.
        score = f1 - near_mae - 0.5 * far_mae - flat_fp - miss_rate
        candidates.append((float(score), float(f1), float(threshold),
                           float(precision), float(recall), float(flat_fp),
                           float(raster_mae), float(near_mae),
                           float(far_mae), float(miss_rate)))
    return max(candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--extra-dataset-dir", action="append", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--validation-trajectories", type=int, default=300)
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-near-x", type=float, default=0.15)
    parser.add_argument("--max-near-x", type=float, default=1.6)
    parser.add_argument("--boundary-loss-weight", type=float, default=4.0)
    parser.add_argument("--flat-frame-weight", type=float, default=3.0)
    parser.add_argument("--continuity-loss-weight", type=float, default=0.25)
    args = parser.parse_args()

    with open(os.path.join(args.source_run, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    privileged = config["algorithm"]["teacher_policy"]["obs_segments"]
    device = torch.device(args.device)
    policy = build_policy(config, metadata, device)
    source_path = os.path.join(
        args.source_run, "model_{}.pt".format(args.checkpoint)
    )
    checkpoint = torch.load(source_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    for module in (policy.encoders[0], policy.visual_height_spatial_row_head):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )

    dataset_dirs = [args.dataset_dir] + args.extra_dataset_dir
    trajectory_dirs = []
    for dataset_dir in dataset_dirs:
        trajectory_dirs.extend(sorted(glob.glob(
            os.path.join(dataset_dir, "trajectory_*")
        )))
    random.Random(args.seed).shuffle(trajectory_dirs)
    validation_dirs = trajectory_dirs[:args.validation_trajectories]
    training_dirs = trajectory_dirs[args.validation_trajectories:]
    print("loading", len(training_dirs), "training trajectories")
    train_arrays = load_split(training_dirs, privileged)
    print("loading", len(validation_dirs), "validation trajectories")
    validation_arrays = load_split(validation_dirs, privileged)
    print("new frames train/validation:", len(train_arrays[0]), len(validation_arrays[0]))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config["policy"].update(
        use_spatial_visual_height_bridge=False,
        use_spatial_visual_height_row_bridge=True,
        use_spatial_visual_height_profile_bridge=False,
        use_visual_height_bridge=True,
        visual_height_frame_age=0.11,
    )
    with (output_dir / "config.json").open("w") as stream:
        json.dump(config, stream, indent=2)

    generator = torch.Generator().manual_seed(args.seed)
    best_score = -float("inf")
    for epoch in range(1, args.epochs + 1):
        policy.train()
        loss_total = 0.0
        batch_count = 0
        for indices in batch_indices(len(train_arrays[0]), args.batch_size, generator):
            index = indices.numpy()
            images = torch.from_numpy(train_arrays[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            target, positive, has_gap, target_edges, _ = make_target(
                train_arrays, index, policy, device,
                args.min_near_x, args.max_near_x,
            )
            logits, depth = predict(policy, images)
            classification = F.binary_cross_entropy_with_logits(
                logits, positive.float(), reduction="none"
            )
            positive_float = positive.float()
            negative_float = (~positive).float()
            positive_loss = (classification * positive_float).sum(dim=-1) \
                / positive_float.sum(dim=-1).clamp_min(1.0)
            negative_loss = (classification * negative_float).sum(dim=-1) \
                / negative_float.sum(dim=-1).clamp_min(1.0)
            per_frame_classification = (
                negative_loss
                + torch.where(positive.any(dim=-1), positive_loss,
                              torch.zeros_like(positive_loss))
            )
            frame_weight = torch.where(
                has_gap,
                torch.ones_like(per_frame_classification),
                torch.full_like(
                    per_frame_classification, args.flat_frame_weight
                ),
            )
            classification_loss = (
                per_frame_classification * frame_weight
            ).sum() / frame_weight.sum().clamp_min(1.0)
            depth_loss = F.smooth_l1_loss(depth, target, reduction="none")
            depth_loss = (depth_loss * positive_float).sum() \
                / positive_float.sum().clamp_min(1.0)
            grid_x = policy.height_measurement_grid.reshape(
                21, 11, 2
            )[:, 0, 0]
            edge_loss = boundary_loss(
                logits, has_gap, target_edges, grid_x
            )
            # One physical Gap should create one contiguous foreground run.
            probability = torch.sigmoid(logits)
            total_variation = torch.abs(
                probability[:, 1:] - probability[:, :-1]
            ).sum(dim=-1)
            continuity_loss = torch.relu(total_variation - 2.0).mean()
            loss = (
                classification_loss + depth_loss
                + args.boundary_loss_weight * edge_loss
                + args.continuity_loss_weight * continuity_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += float(loss)
            batch_count += 1
        metrics = evaluate(policy, validation_arrays, args.batch_size, device)
        (score, f1, threshold, precision, recall, flat_fp, raster_mae,
         near_mae, far_mae, miss_rate) = metrics
        print(
            "epoch={:02d} loss={:.4f} score={:.4f} f1={:.4f} threshold={:.3f} "
            "precision={:.4f} recall={:.4f} flat_fp={:.4f} "
            "near_mae_m={:.4f} far_mae_m={:.4f} miss={:.4f} "
            "raster_mae_m={:.4f}".format(
                epoch, loss_total / batch_count, score, f1, threshold,
                precision, recall, flat_fp, near_mae, far_mae, miss_rate,
                raster_mae / policy.height_measurements_scale,
            ), flush=True,
        )
        checkpoint["model_state_dict"] = policy.state_dict()
        checkpoint["iter"] = args.checkpoint + epoch
        torch.save(checkpoint, output_dir / "model_last.pt")
        if score > best_score:
            best_score = score
            torch.save(checkpoint, output_dir / "model_best.pt")
            torch.save(
                checkpoint,
                output_dir / "model_{}.pt".format(args.checkpoint + epoch),
            )
            config["policy"]["visual_height_confidence_threshold"] = threshold
            with (output_dir / "config.json").open("w") as stream:
                json.dump(config, stream, indent=2)
            with (output_dir / "best_metrics.json").open("w") as stream:
                json.dump({
                    "epoch": epoch, "score": score, "f1": f1,
                    "threshold": threshold,
                    "precision": precision, "recall": recall,
                    "flat_frame_fp_rate": flat_fp,
                    "near_edge_mae_m": near_mae,
                    "far_edge_mae_m": far_mae,
                    "gap_frame_miss_rate": miss_rate,
                    "raster_mae_m": raster_mae / policy.height_measurements_scale,
                }, stream, indent=2)


if __name__ == "__main__":
    main()
