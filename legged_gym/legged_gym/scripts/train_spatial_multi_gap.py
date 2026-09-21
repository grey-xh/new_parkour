#!/usr/bin/env python3
"""Train a deployable full-spatial two-Gap observer on capture-aligned frames.

Only ``visual_gap_spatial_head`` is optimized. The model_25000 depth encoder,
recurrent controller, actor and belief adapter remain bitwise unchanged.
"""

import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_spatial_height_map import build_policy, load_split


def make_targets(arrays, indices, slots, device, min_near_x, max_near_x):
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
    order = torch.argsort(
        torch.where(eligible, near, torch.full_like(near, torch.inf)), dim=-1
    )[..., :slots]
    selected = torch.gather(
        geometry, 1, order.unsqueeze(-1).expand(-1, -1, geometry.shape[-1])
    )
    present = torch.gather(eligible, 1, order)
    return present, selected[..., [0, 2]], selected[..., 5], selected


def predict_full(policy, images):
    raw = policy.dedicated_visual_gap_observer(
        images.reshape(-1, 1, 48, 64)
    ).reshape(images.shape[0], policy.max_gap_slots, policy.gap_feature_dim + 1)
    near = -0.5 + 3.0 * torch.sigmoid(raw[..., 0])
    near_y = 3.5 * torch.tanh(raw[..., 1])
    width = 0.2 + 0.7 * torch.sigmoid(raw[..., 4])
    heading = 0.5 * np.pi * torch.tanh(raw[..., 6])
    far = near + width * torch.cos(heading)
    far_y = near_y + width * torch.sin(heading)
    geometry = torch.stack((
        near, near_y, far, far_y, width, F.softplus(raw[..., 5]), heading,
    ), dim=-1)
    return raw[..., 7], geometry


def predict(policy, images):
    logits, geometry = predict_full(policy, images)
    return logits, geometry[..., [0, 2]], geometry[..., 5]


def batches(length, batch_size, generator):
    order = torch.randperm(length, generator=generator)
    for start in range(0, length, batch_size):
        yield order[start:start + batch_size].numpy()


@torch.no_grad()
def evaluate(policy, arrays, args, device):
    logits, edges, depths = [], [], []
    targets, target_edges, target_depths = [], [], []
    policy.eval()
    for start in range(0, len(arrays[0]), args.batch_size):
        index = np.arange(start, min(start + args.batch_size, len(arrays[0])))
        images = torch.from_numpy(arrays[0][index]).to(
            device=device, dtype=torch.float32
        ) / 255.0
        present, true_edges, true_depth, _ = make_targets(
            arrays, index, policy.max_gap_slots, device,
            args.min_near_x, args.max_near_x,
        )
        logit, edge, depth = predict(policy, images)
        logits.append(logit.cpu()); edges.append(edge.cpu())
        depths.append(depth.cpu()); targets.append(present.cpu())
        target_edges.append(true_edges.cpu()); target_depths.append(true_depth.cpu())
    confidence = torch.sigmoid(torch.cat(logits))
    edge = torch.cat(edges); depth = torch.cat(depths)
    target = torch.cat(targets); true_edge = torch.cat(target_edges)
    true_depth = torch.cat(target_depths)
    candidates = []
    for threshold in torch.linspace(0.30, 0.85, 23):
        active = confidence > threshold
        tp = (active & target).sum().float()
        precision = tp / active.sum().clamp_min(1)
        recall = tp / target.sum().clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1.0e-8)
        flat_fp = (active & ~target).sum().float() / (~target).sum().clamp_min(1)
        matched = active & target
        if matched.any():
            absolute = (edge[matched] - true_edge[matched]).abs().flatten()
            edge_mae = absolute.mean()
            edge_p95 = torch.quantile(absolute, 0.95)
            depth_mae = (depth[matched] - true_depth[matched]).abs().mean()
        else:
            edge_mae = edge_p95 = depth_mae = torch.tensor(2.0)
        second = target[:, 1]
        second_recall = (
            (active[:, 1] & second).sum().float() / second.sum().clamp_min(1)
        )
        score = f1 + second_recall - edge_mae - edge_p95 - flat_fp
        candidates.append(tuple(float(x) for x in (
            score, f1, threshold, precision, recall, flat_fp,
            edge_mae, edge_p95, depth_mae, second_recall,
        )))
    return max(candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--extra-dataset-dir", type=Path, action="append", default=[],
        help=("Additional training-only split(s). Validation is always drawn "
              "from --dataset-dir so a fresh held-out split is never leaked."),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-trajectories", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8251)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-near-x", type=float, default=0.20)
    parser.add_argument("--max-near-x", type=float, default=2.50)
    parser.add_argument("--edge-weight", type=float, default=10.0)
    parser.add_argument("--hard-edge-weight", type=float, default=3.0)
    parser.add_argument("--hard-edge-fraction", type=float, default=0.25)
    parser.add_argument("--depth-weight", type=float, default=0.5)
    parser.add_argument("--lateral-weight", type=float, default=2.0)
    parser.add_argument("--heading-weight", type=float, default=1.0)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text())
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    config["policy"].update(
        use_spatial_visual_gap_head=True,
        bounded_spatial_gap_head=True,
        use_dedicated_visual_gap_observer=True,
        use_spatial_visual_gap_multi_interval_bridge=False,
        use_spatial_visual_gap_interval_bridge=False,
        use_regular_gap_prior=False,
        belief_fusion_alpha=0.0,
    )
    policy = build_policy(config, metadata, device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    incompatible = policy.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )
    expected_missing = {
        name for name in policy.state_dict()
        if name.startswith("dedicated_visual_gap_observer.")
    }
    if (
        set(incompatible.missing_keys) not in (set(), expected_missing)
        or incompatible.unexpected_keys
    ):
        raise RuntimeError(
            "Unexpected checkpoint mismatch: missing={} unexpected={}".format(
                incompatible.missing_keys, incompatible.unexpected_keys
            )
        )
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    for parameter in policy.dedicated_visual_gap_observer.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        policy.dedicated_visual_gap_observer.parameters(), lr=args.learning_rate
    )

    trajectories = sorted(glob.glob(str(args.dataset_dir / "trajectory_*")))
    random.Random(args.seed).shuffle(trajectories)
    validation_dirs = trajectories[:args.validation_trajectories]
    training_dirs = trajectories[args.validation_trajectories:]
    extra_training_dirs = []
    for directory in args.extra_dataset_dir:
        extra_training_dirs.extend(
            sorted(glob.glob(str(directory / "trajectory_*")))
        )
    training_dirs.extend(extra_training_dirs)
    privileged = config["algorithm"]["teacher_policy"]["obs_segments"]
    training = load_split(training_dirs, privileged)
    validation = load_split(validation_dirs, privileged)
    print(
        "trajectories train/validation:", len(training_dirs), len(validation_dirs),
        "new frames:", len(training[0]), len(validation[0]), flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -float("inf")
    initial_iteration = int(checkpoint.get("iter", 25000))
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        policy.train(); total = 0.0; count = 0
        for index in batches(len(training[0]), args.batch_size, generator):
            images = torch.from_numpy(training[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            target, true_edges, true_depth, true_geometry = make_targets(
                training, index, policy.max_gap_slots, device,
                args.min_near_x, args.max_near_x,
            )
            logits, predicted_geometry = predict_full(policy, images)
            edge = predicted_geometry[..., [0, 2]]
            depth = predicted_geometry[..., 5]
            raw_bce = F.binary_cross_entropy_with_logits(
                logits, target.float(), reduction="none"
            )
            positive = target.sum(dim=0).clamp_min(1)
            negative = (~target).sum(dim=0).clamp_min(1)
            classification = (
                (raw_bce * target).sum(dim=0) / positive
                + (raw_bce * ~target).sum(dim=0) / negative
            ).mean()
            if target.any():
                edge_terms = F.smooth_l1_loss(
                    edge[target], true_edges[target], beta=0.03,
                    reduction="none",
                ).mean(dim=-1)
                hard_count = max(
                    1, int(args.hard_edge_fraction * edge_terms.numel())
                )
                hard_edge_loss = torch.topk(
                    edge_terms, hard_count, sorted=False
                ).values.mean()
                edge_loss = (
                    edge_terms.mean()
                    + args.hard_edge_weight * hard_edge_loss
                )
                depth_loss = F.smooth_l1_loss(
                    depth[target], true_depth[target], beta=0.05
                )
                lateral_loss = F.smooth_l1_loss(
                    predicted_geometry[..., [1, 3]][target],
                    true_geometry[..., [1, 3]][target], beta=0.05,
                )
                heading_delta = (
                    predicted_geometry[..., 6][target]
                    - true_geometry[..., 6][target]
                )
                heading_delta = torch.atan2(
                    torch.sin(heading_delta), torch.cos(heading_delta)
                )
                heading_loss = F.smooth_l1_loss(
                    heading_delta, torch.zeros_like(heading_delta), beta=0.05
                )
            else:
                edge_loss = depth_loss = logits.sum() * 0.0
                lateral_loss = heading_loss = logits.sum() * 0.0
            loss = (
                classification + args.edge_weight * edge_loss
                + args.depth_weight * depth_loss
                + args.lateral_weight * lateral_loss
                + args.heading_weight * heading_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward(); optimizer.step()
            total += float(loss); count += 1

        metrics = evaluate(policy, validation, args, device)
        (score, f1, threshold, precision, recall, flat_fp,
         edge_mae, edge_p95, depth_mae, second_recall) = metrics
        print(
            f"epoch={epoch:03d} loss={total/max(count,1):.4f} score={score:.4f} "
            f"f1={f1:.4f} threshold={threshold:.3f} precision={precision:.4f} "
            f"recall={recall:.4f} flat_fp={flat_fp:.4f} "
            f"edge_mae={edge_mae:.4f} edge_p95={edge_p95:.4f} "
            f"second_recall={second_recall:.4f}", flush=True,
        )
        checkpoint["model_state_dict"] = policy.state_dict()
        checkpoint["iter"] = initial_iteration + epoch
        torch.save(checkpoint, args.output_dir / "model_last.pt")
        if score > best_score:
            best_score = score
            config["policy"]["analytic_gap_confidence_threshold"] = threshold
            torch.save(checkpoint, args.output_dir / "model_best.pt")
            (args.output_dir / "config.json").write_text(
                json.dumps(config, indent=2) + "\n"
            )
            (args.output_dir / "best_metrics.json").write_text(json.dumps({
                "epoch": epoch, "score": score, "f1": f1,
                "threshold": threshold, "precision": precision,
                "recall": recall, "flat_frame_fp_rate": flat_fp,
                "edge_mae_m": edge_mae, "edge_p95_m": edge_p95,
                "depth_mae_m": depth_mae,
                "second_gap_recall": second_recall,
                "train_trajectories": len(training_dirs),
                "extra_train_trajectories": len(extra_training_dirs),
                "validation_trajectories": len(validation_dirs),
                "split_seed": args.seed,
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
