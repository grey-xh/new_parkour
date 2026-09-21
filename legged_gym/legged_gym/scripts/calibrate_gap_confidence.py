#!/usr/bin/env python3
"""Calibrate Gap confidence as geometric reliability, not mere presence."""

import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_spatial_height_map import build_policy, load_split
from train_spatial_multi_gap import make_targets, predict


def evaluate(policy, arrays, args, device):
    confidence, predicted, target, edges = [], [], [], []
    policy.eval()
    with torch.no_grad():
        for start in range(0, len(arrays[0]), args.batch_size):
            index = np.arange(start, min(start + args.batch_size, len(arrays[0])))
            image = torch.from_numpy(arrays[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            present, true_edges, _, _ = make_targets(
                arrays, index, policy.max_gap_slots, device,
                args.min_near_x, args.max_near_x,
            )
            logits, pred_edges, _ = predict(policy, image)
            confidence.append(torch.sigmoid(logits).cpu())
            predicted.append(pred_edges.cpu()); target.append(present.cpu())
            edges.append(true_edges.cpu())
    confidence = torch.cat(confidence)
    predicted = torch.cat(predicted); target = torch.cat(target)
    edges = torch.cat(edges)
    geometry_error = (predicted - edges).abs().amax(dim=-1)
    accurate = target & (geometry_error <= args.accurate_edge_error)
    candidates = []
    for threshold in torch.linspace(0.1, 0.95, 35):
        active = confidence > threshold
        selected = active & target
        tp = (active & accurate).sum().float()
        precision = tp / active.sum().clamp_min(1)
        accurate_recall = tp / accurate.sum().clamp_min(1)
        flat_fp = (active & ~target).sum().float() / (~target).sum().clamp_min(1)
        if selected.any():
            values = (predicted[selected] - edges[selected]).abs().flatten()
            edge_mae = values.mean(); edge_p95 = torch.quantile(values, 0.95)
        else:
            edge_mae = edge_p95 = torch.tensor(2.0)
        second_recall = (active[:, 1] & target[:, 1]).sum().float() \
            / target[:, 1].sum().clamp_min(1)
        second_accurate_recall = (
            (active[:, 1] & accurate[:, 1]).sum().float()
            / accurate[:, 1].sum().clamp_min(1)
        )
        gate_penalty = max(float(edge_p95) - args.accurate_edge_error, 0.0) * 10.0
        score = (
            float(precision + accurate_recall + second_recall)
            - float(flat_fp) - gate_penalty
        )
        candidates.append((
            score, float(threshold), float(precision), float(accurate_recall),
            float(flat_fp), float(edge_mae), float(edge_p95),
            float(second_recall), float(second_accurate_recall),
        ))
    passing = [item for item in candidates if item[6] <= args.accurate_edge_error]
    return max(passing or candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--extra-dataset-dir", type=Path, action="append", default=[],
        help="Additional training-only split(s); never used for validation.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-trajectories", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8251)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--min-near-x", type=float, default=0.20)
    parser.add_argument("--max-near-x", type=float, default=2.50)
    parser.add_argument("--accurate-edge-error", type=float, default=0.20)
    parser.add_argument("--quality-temperature", type=float, default=0.03)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = json.loads(args.config.read_text())
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text())
    policy = build_policy(config, metadata, device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    output_layer = policy.dedicated_visual_gap_observer[-1]
    output_layer.weight.requires_grad_(True)
    output_layer.bias.requires_grad_(True)
    optimizer = torch.optim.Adam(output_layer.parameters(), lr=args.learning_rate)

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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -float("inf")
    confidence_rows = torch.tensor(
        [policy.gap_feature_dim + slot * (policy.gap_feature_dim + 1)
         for slot in range(policy.max_gap_slots)],
        device=device,
    )
    generator = torch.Generator().manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(training[0]), generator=generator).numpy()
        policy.train(); total = 0.0; batches = 0
        for start in range(0, len(order), args.batch_size):
            index = order[start:start + args.batch_size]
            image = torch.from_numpy(training[0][index]).to(
                device=device, dtype=torch.float32
            ) / 255.0
            present, true_edges, _, _ = make_targets(
                training, index, policy.max_gap_slots, device,
                args.min_near_x, args.max_near_x,
            )
            logits, predicted_edges, _ = predict(policy, image)
            error = (predicted_edges.detach() - true_edges).abs().amax(dim=-1)
            quality = present.float() * torch.sigmoid(
                (args.accurate_edge_error - error) / args.quality_temperature
            )
            loss = F.binary_cross_entropy_with_logits(logits, quality)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            # Geometry rows share this Linear layer but must remain bitwise
            # frozen. Remove their gradients explicitly.
            geometry_rows = torch.ones(
                output_layer.out_features, dtype=torch.bool, device=device
            )
            geometry_rows[confidence_rows] = False
            output_layer.weight.grad[geometry_rows] = 0.0
            output_layer.bias.grad[geometry_rows] = 0.0
            optimizer.step(); total += float(loss); batches += 1

        metrics = evaluate(policy, validation, args, device)
        (score, threshold, precision, recall, flat_fp, edge_mae,
         edge_p95, second_recall, second_accurate_recall) = metrics
        print(
            f"epoch={epoch:03d} loss={total/max(batches,1):.4f} score={score:.4f} "
            f"threshold={threshold:.3f} precision={precision:.4f} "
            f"accurate_recall={recall:.4f} flat_fp={flat_fp:.4f} "
            f"edge_mae={edge_mae:.4f} edge_p95={edge_p95:.4f} "
            f"second_recall={second_recall:.4f}", flush=True,
        )
        checkpoint["model_state_dict"] = policy.state_dict()
        if score > best_score:
            best_score = score
            config["policy"]["analytic_gap_confidence_threshold"] = threshold
            torch.save(checkpoint, args.output_dir / "model_best.pt")
            (args.output_dir / "config.json").write_text(
                json.dumps(config, indent=2) + "\n"
            )
            (args.output_dir / "best_metrics.json").write_text(json.dumps({
                "epoch": epoch, "score": score, "threshold": threshold,
                "precision": precision, "accurate_recall": recall,
                "flat_frame_fp_rate": flat_fp, "edge_mae_m": edge_mae,
                "edge_p95_m": edge_p95,
                "second_gap_recall": second_recall,
                "second_gap_accurate_recall": second_accurate_recall,
                "accurate_edge_error_m": args.accurate_edge_error,
                "train_trajectories": len(training_dirs),
                "extra_train_trajectories": len(extra_training_dirs),
                "validation_trajectories": len(validation_dirs),
                "split_seed": args.seed,
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
