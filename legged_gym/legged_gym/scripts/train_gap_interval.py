#!/usr/bin/env python3
"""Train a structured nearest-Gap interval detector from capture-time depth."""

import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_spatial_height_map import (
    batch_indices,
    build_policy,
    load_split,
    make_target,
)


def predict(policy, images):
    spatial = policy.encoders[0].conv(images.reshape(-1, 1, 48, 64))
    raw = policy.visual_gap_interval_head(
        spatial.mean(dim=-1).flatten(start_dim=1)
    )
    presence_logit = raw[:, 0]
    near = -0.5 + 3.0 * torch.sigmoid(raw[:, 1])
    width = 0.2 + 0.7 * torch.sigmoid(raw[:, 2])
    far = near + width
    depth = F.softplus(raw[:, 3])
    return presence_logit, near, far, depth


@torch.no_grad()
def evaluate(policy, arrays, batch_size, device, min_near_x, max_near_x):
    predictions = []
    policy.eval()
    for start in range(0, len(arrays[0]), batch_size):
        indices = np.arange(start, min(start + batch_size, len(arrays[0])))
        images = torch.from_numpy(arrays[0][indices]).to(
            device=device, dtype=torch.float32
        ) / 255.0
        _, _, has_gap, edges, target_depth = make_target(
            arrays, indices, policy, device, min_near_x, max_near_x
        )
        raw = predict(policy, images)
        predictions.append(tuple(value.cpu() for value in raw) + (
            has_gap.cpu(), edges.cpu(), target_depth.cpu(),
        ))
    values = [torch.cat(items) for items in zip(*predictions)]
    logits, near, far, depth, has_gap, edges, target_depth = values
    confidence = torch.sigmoid(logits)
    candidates = []
    for threshold in torch.linspace(0.1, 0.9, 33):
        active = confidence > threshold
        true_positive = (active & has_gap).sum().float()
        precision = true_positive / active.sum().clamp_min(1)
        recall = true_positive / has_gap.sum().clamp_min(1)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1.0e-8)
        flat_fp = (active & ~has_gap).sum().float() / (~has_gap).sum().clamp_min(1)
        miss = (has_gap & ~active).sum().float() / has_gap.sum().clamp_min(1)
        both = active & has_gap
        if both.any():
            near_mae = (near[both] - edges[both, 0]).abs().mean()
            far_mae = (far[both] - edges[both, 1]).abs().mean()
            depth_mae = (depth[both] - target_depth[both]).abs().mean()
        else:
            near_mae = far_mae = depth_mae = torch.tensor(2.0)
        score = f1 - near_mae - 0.5 * far_mae - flat_fp - miss
        candidates.append((
            float(score), float(f1), float(threshold), float(precision),
            float(recall), float(flat_fp), float(miss), float(near_mae),
            float(far_mae), float(depth_mae),
        ))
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
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--validation-trajectories", type=int, default=390)
    parser.add_argument("--seed", type=int, default=813)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-near-x", type=float, default=0.15)
    parser.add_argument("--max-near-x", type=float, default=2.2)
    parser.add_argument("--flat-frame-weight", type=float, default=3.0)
    parser.add_argument("--edge-loss-weight", type=float, default=5.0)
    parser.add_argument("--depth-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--train-encoder", action="store_true",
        help="Also fine-tune the shared depth encoder (unsafe for a frozen actor).",
    )
    args = parser.parse_args()

    with open(os.path.join(args.source_run, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    device = torch.device(args.device)
    policy = build_policy(config, metadata, device)
    source_path = os.path.join(
        args.source_run, "model_{}.pt".format(args.checkpoint)
    )
    checkpoint = torch.load(source_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    trainable_modules = [policy.visual_gap_interval_head]
    if args.train_encoder:
        trainable_modules.append(policy.encoders[0])
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )

    trajectory_dirs = []
    for dataset_dir in [args.dataset_dir] + args.extra_dataset_dir:
        trajectory_dirs.extend(sorted(glob.glob(
            os.path.join(dataset_dir, "trajectory_*")
        )))
    random.Random(args.seed).shuffle(trajectory_dirs)
    validation_dirs = trajectory_dirs[:args.validation_trajectories]
    training_dirs = trajectory_dirs[args.validation_trajectories:]
    print("loading", len(training_dirs), "training trajectories")
    train_arrays = load_split(
        training_dirs, config["algorithm"]["teacher_policy"]["obs_segments"]
    )
    print("loading", len(validation_dirs), "validation trajectories")
    validation_arrays = load_split(
        validation_dirs, config["algorithm"]["teacher_policy"]["obs_segments"]
    )
    print("new frames train/validation:", len(train_arrays[0]), len(validation_arrays[0]))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config["policy"].update(
        use_spatial_visual_height_bridge=False,
        use_spatial_visual_height_row_bridge=False,
        use_spatial_visual_gap_interval_bridge=True,
        use_spatial_visual_height_profile_bridge=False,
        use_visual_height_bridge=True,
        visual_height_near_dilation_rows=0,
        visual_height_frame_age=0.11,
    )
    best_score = -float("inf")
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        policy.train()
        loss_total = 0.0
        batches = 0
        for indices in batch_indices(len(train_arrays[0]), args.batch_size, generator):
            index = indices.numpy()
            images = torch.from_numpy(train_arrays[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            _, _, has_gap, edges, target_depth = make_target(
                train_arrays, index, policy, device,
                args.min_near_x, args.max_near_x,
            )
            presence, near, far, depth = predict(policy, images)
            classification = F.binary_cross_entropy_with_logits(
                presence, has_gap.float(), reduction="none"
            )
            weights = torch.where(
                has_gap, torch.ones_like(classification),
                torch.full_like(classification, args.flat_frame_weight),
            )
            classification = (classification * weights).sum() / weights.sum()
            if has_gap.any():
                edge_loss = F.smooth_l1_loss(
                    torch.stack((near, far), dim=-1)[has_gap], edges[has_gap],
                    beta=0.05,
                )
                depth_loss = F.smooth_l1_loss(
                    depth[has_gap], target_depth[has_gap], beta=0.05
                )
            else:
                edge_loss = depth_loss = presence.sum() * 0.0
            loss = (
                classification + args.edge_loss_weight * edge_loss
                + args.depth_loss_weight * depth_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += float(loss)
            batches += 1
        metrics = evaluate(
            policy, validation_arrays, args.batch_size, device,
            args.min_near_x, args.max_near_x,
        )
        (score, f1, threshold, precision, recall, flat_fp, miss,
         near_mae, far_mae, depth_mae) = metrics
        print(
            "epoch={:02d} loss={:.4f} score={:.4f} f1={:.4f} threshold={:.3f} "
            "precision={:.4f} recall={:.4f} flat_fp={:.4f} miss={:.4f} "
            "near_mae_m={:.4f} far_mae_m={:.4f} depth_mae_m={:.4f}".format(
                epoch, loss_total / batches, score, f1, threshold, precision,
                recall, flat_fp, miss, near_mae, far_mae, depth_mae,
            ), flush=True,
        )
        checkpoint["model_state_dict"] = policy.state_dict()
        checkpoint["iter"] = args.checkpoint + epoch
        torch.save(checkpoint, output_dir / "model_last.pt")
        if score > best_score:
            best_score = score
            config["policy"]["visual_height_confidence_threshold"] = threshold
            torch.save(checkpoint, output_dir / "model_best.pt")
            torch.save(
                checkpoint,
                output_dir / "model_{}.pt".format(args.checkpoint + epoch),
            )
            with (output_dir / "config.json").open("w") as stream:
                json.dump(config, stream, indent=2)
            with (output_dir / "best_metrics.json").open("w") as stream:
                json.dump({
                    "epoch": epoch, "score": score, "f1": f1,
                    "threshold": threshold, "precision": precision,
                    "recall": recall, "flat_frame_fp_rate": flat_fp,
                    "gap_frame_miss_rate": miss,
                    "near_edge_mae_m": near_mae,
                    "far_edge_mae_m": far_mae,
                    "depth_mae_m": depth_mae,
                }, stream, indent=2)


if __name__ == "__main__":
    main()
