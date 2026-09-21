#!/usr/bin/env python3
"""Train capture-aligned, distance-ordered multi-Gap interval candidates."""

import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_spatial_height_map import batch_indices, build_policy, load_split


def make_targets(arrays, indices, slots, device, min_near_x, max_near_x):
    """Return sorted visible-range objects without inventing future Gaps."""
    geometry = torch.from_numpy(arrays[3][indices]).to(
        device=device, dtype=torch.float32
    )
    valid = torch.from_numpy(arrays[4][indices]).to(device=device).bool()
    future = torch.from_numpy(arrays[5][indices]).to(device=device).bool()
    near = geometry[..., 0]
    far = geometry[..., 2]
    eligible = (
        valid & future & (near >= min_near_x) & (near <= max_near_x)
        & (far > near)
    )
    order = torch.argsort(torch.where(
        eligible, near, torch.full_like(near, torch.inf)
    ), dim=-1)
    order = order[..., :slots]
    selected = torch.gather(
        geometry, 1, order.unsqueeze(-1).expand(-1, -1, geometry.shape[-1])
    )
    present = torch.gather(eligible, 1, order)
    edges = selected[..., [0, 2]]
    depth = selected[..., 5]
    return present, edges, depth


def predict(policy, images):
    spatial = policy.encoders[0].conv(images.reshape(-1, 1, 48, 64))
    raw = policy.visual_gap_multi_interval_head(
        spatial.mean(dim=-1).flatten(start_dim=1)
    ).reshape(images.shape[0], policy.max_gap_slots, 4)
    presence = raw[..., 0]
    near = -0.5 + 3.0 * torch.sigmoid(raw[..., 1])
    width = 0.2 + 0.7 * torch.sigmoid(raw[..., 2])
    far = near + width
    depth = F.softplus(raw[..., 3])
    return raw, presence, torch.stack((near, far), dim=-1), depth


@torch.no_grad()
def evaluate(policy, arrays, batch_size, device, min_near_x, max_near_x):
    logits, pred_edges, pred_depths = [], [], []
    targets, target_edges, target_depths = [], [], []
    policy.eval()
    for start in range(0, len(arrays[0]), batch_size):
        index = np.arange(start, min(start + batch_size, len(arrays[0])))
        images = torch.from_numpy(arrays[0][index]).to(
            device=device, dtype=torch.float32
        ) / 255.0
        present, edges, depth = make_targets(
            arrays, index, policy.max_gap_slots, device,
            min_near_x, max_near_x,
        )
        _, logit, predicted_edges, predicted_depth = predict(policy, images)
        logits.append(logit.cpu()); pred_edges.append(predicted_edges.cpu())
        pred_depths.append(predicted_depth.cpu()); targets.append(present.cpu())
        target_edges.append(edges.cpu()); target_depths.append(depth.cpu())
    confidence = torch.sigmoid(torch.cat(logits))
    pred_edges = torch.cat(pred_edges); pred_depths = torch.cat(pred_depths)
    targets = torch.cat(targets); target_edges = torch.cat(target_edges)
    target_depths = torch.cat(target_depths)
    candidates = []
    for threshold in torch.linspace(0.1, 0.9, 33):
        active = confidence > threshold
        tp = (active & targets).sum().float()
        precision = tp / active.sum().clamp_min(1)
        recall = tp / targets.sum().clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
        flat_fp = (active & ~targets).sum().float() / (~targets).sum().clamp_min(1)
        both = active & targets
        if both.any():
            edge_mae = (pred_edges[both] - target_edges[both]).abs().mean()
            depth_mae = (pred_depths[both] - target_depths[both]).abs().mean()
        else:
            edge_mae = depth_mae = torch.tensor(2.0)
        second = targets[:, 1]
        second_recall = ((active[:, 1] & second).sum().float()
                         / second.sum().clamp_min(1))
        score = f1 + 0.5 * second_recall - edge_mae - flat_fp
        candidates.append(tuple(float(x) for x in (
            score, f1, threshold, precision, recall, flat_fp,
            edge_mae, depth_mae, second_recall,
        )))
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
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--validation-trajectories", type=int, default=300)
    parser.add_argument("--seed", type=int, default=813)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-near-x", type=float, default=0.15)
    parser.add_argument(
        "--max-near-x", type=float, default=1.5,
        help="Capture-time local observation bound; do not label occluded future Gaps.",
    )
    parser.add_argument("--flat-weight", type=float, default=2.0)
    parser.add_argument("--edge-weight", type=float, default=5.0)
    parser.add_argument("--depth-weight", type=float, default=1.0)
    args = parser.parse_args()

    with open(os.path.join(args.source_run, "config.json")) as stream:
        config = json.load(stream)
    with open(os.path.join(args.dataset_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    device = torch.device(args.device)
    policy = build_policy(config, metadata, device)
    checkpoint = torch.load(
        os.path.join(args.source_run, f"model_{args.checkpoint}.pt"),
        map_location=device,
    )
    policy.load_state_dict(checkpoint["model_state_dict"])
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    for parameter in policy.visual_gap_multi_interval_head.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        policy.visual_gap_multi_interval_head.parameters(), lr=args.learning_rate
    )

    trajectories = []
    for directory in [args.dataset_dir] + args.extra_dataset_dir:
        trajectories.extend(sorted(glob.glob(os.path.join(directory, "trajectory_*"))))
    random.Random(args.seed).shuffle(trajectories)
    validation = load_split(
        trajectories[:args.validation_trajectories],
        config["algorithm"]["teacher_policy"]["obs_segments"],
    )
    training = load_split(
        trajectories[args.validation_trajectories:],
        config["algorithm"]["teacher_policy"]["obs_segments"],
    )
    print("new frames train/validation:", len(training[0]), len(validation[0]))
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    config["policy"].update(
        use_spatial_visual_gap_interval_bridge=False,
        use_spatial_visual_gap_multi_interval_bridge=True,
        use_height_profile_gap_objects=True,
    )
    config["algorithm"]["visual_gap_label_min_x"] = args.min_near_x
    config["algorithm"]["visual_gap_label_max_x"] = args.max_near_x
    best_score = -float("inf")
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        policy.train(); total = 0.0; batches = 0
        for indices in batch_indices(len(training[0]), args.batch_size, generator):
            index = indices.numpy()
            images = torch.from_numpy(training[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            target, edges, depth = make_targets(
                training, index, policy.max_gap_slots, device,
                args.min_near_x, args.max_near_x,
            )
            _, logits, predicted_edges, predicted_depth = predict(policy, images)
            classification_raw = F.binary_cross_entropy_with_logits(
                logits, target.float(), reduction="none"
            )
            # Normalize positives and negatives independently per rank. The
            # second visible Gap occurs in only about 10% of capture frames;
            # a global BCE otherwise learns the trivial always-empty slot.
            positive_count = target.sum(dim=0).clamp_min(1)
            negative_count = (~target).sum(dim=0).clamp_min(1)
            positive_loss = (
                classification_raw * target.float()
            ).sum(dim=0) / positive_count
            negative_loss = (
                classification_raw * (~target).float()
            ).sum(dim=0) / negative_count
            has_positive = target.any(dim=0)
            slot_loss = negative_loss + torch.where(
                has_positive, positive_loss, torch.zeros_like(positive_loss)
            )
            classification = slot_loss.mean()
            if target.any():
                edge_loss = F.smooth_l1_loss(
                    predicted_edges[target], edges[target], beta=0.05
                )
                depth_loss = F.smooth_l1_loss(
                    predicted_depth[target], depth[target], beta=0.05
                )
            else:
                edge_loss = depth_loss = logits.sum() * 0.0
            loss = (classification + args.edge_weight * edge_loss
                    + args.depth_weight * depth_loss)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss); batches += 1
        metrics = evaluate(
            policy, validation, args.batch_size, device,
            args.min_near_x, args.max_near_x,
        )
        score, f1, threshold, precision, recall, flat_fp, edge_mae, depth_mae, second_recall = metrics
        print(
            f"epoch={epoch:02d} loss={total/batches:.4f} score={score:.4f} "
            f"f1={f1:.4f} threshold={threshold:.3f} precision={precision:.4f} "
            f"recall={recall:.4f} flat_fp={flat_fp:.4f} edge_mae_m={edge_mae:.4f} "
            f"depth_mae_m={depth_mae:.4f} second_recall={second_recall:.4f}",
            flush=True,
        )
        checkpoint["model_state_dict"] = policy.state_dict()
        checkpoint["iter"] = args.checkpoint + epoch
        torch.save(checkpoint, output / "model_last.pt")
        if score > best_score:
            best_score = score
            config["policy"]["analytic_gap_confidence_threshold"] = threshold
            torch.save(checkpoint, output / "model_best.pt")
            torch.save(checkpoint, output / f"model_{args.checkpoint + epoch}.pt")
            (output / "config.json").write_text(json.dumps(config, indent=2))
            (output / "best_metrics.json").write_text(json.dumps({
                "epoch": epoch, "score": score, "f1": f1,
                "threshold": threshold, "precision": precision,
                "recall": recall, "flat_frame_fp_rate": flat_fp,
                "edge_mae_m": edge_mae, "depth_mae_m": depth_mae,
                "second_gap_recall": second_recall,
            }, indent=2))


if __name__ == "__main__":
    main()
