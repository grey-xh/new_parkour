#!/usr/bin/env python3
"""Train the deployable TTBE write gate from recorded compact two-Gap runs.

The gate never receives simulator labels at inference. During training, GT
labels a delivered camera frame as acceptable when its age-aligned geometry is
not materially worse than the propagated memory. This deliberately does *not*
require the visual frame itself to be below the final 0.20 m target: a modestly
imperfect image can still correct accumulated propagation drift. The gate is
applied only to refreshes of an existing identity; the existing two-frame rule
continues to create new Gap identities.
"""

import argparse
import glob
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rsl_rl.utils.data_compresser import decompress_normalized_image
from train_spatial_height_map import build_policy


def load_trajectory(directory, component_names):
    pieces = []
    for path in sorted(directory.glob("traj_*.pickle")):
        with path.open("rb") as stream:
            pieces.append(pickle.load(stream))
    merged = {
        name: np.concatenate([piece[name] for piece in pieces], axis=0)
        for name in pieces[0]
    }
    observations = []
    for name in component_names:
        value = merged["obs_" + name]
        if name == "forward_depth":
            value = decompress_normalized_image(value)
        observations.append(value.reshape(value.shape[0], -1))
    merged["observations"] = np.concatenate(observations, axis=-1)
    return merged


def edge_error_to_any_future(geometry, targets, valid, future):
    """Return min max-edge error against any future GT Gap for each slot."""
    slots = geometry.shape[0]
    available = valid & future
    if not available.any():
        return np.full(slots, np.inf, dtype=np.float32)
    target_edges = targets[available][:, [0, 2]]
    candidate_edges = geometry[:, [0, 2]]
    error = np.abs(
        candidate_edges[:, None, :] - target_edges[None, :, :]
    ).max(axis=-1)
    return error.min(axis=-1)


@torch.no_grad()
def collect_examples(policy, directories, component_names, device, args):
    features, labels = [], []
    counts = {"frames": 0, "eligible": 0, "positive": 0}
    policy.eval()
    for directory in directories:
        trajectory = load_trajectory(directory, component_names)
        policy.reset()
        for index, observation in enumerate(trajectory["observations"]):
            tensor = torch.from_numpy(observation).to(
                device=device, dtype=torch.float32
            ).unsqueeze(0)
            policy.act_inference(tensor)
            prediction = policy.get_auxiliary_predictions()
            base_write = prediction["base_visual_write_mask"][0].bool().cpu().numpy()
            has_memory = prediction["memory_valid_mask"][0].bool().cpu().numpy()
            eligible = base_write & has_memory
            counts["frames"] += 1
            if not eligible.any():
                continue
            candidate = prediction["aligned_visual_gap"][0].cpu().numpy()
            propagated = prediction["propagated_gap"][0].cpu().numpy()
            targets = trajectory["aux_gap_geometry_gt"][index]
            valid = trajectory["aux_gap_valid_gt"][index].astype(bool)
            future = trajectory["aux_gap_future_gt"][index].astype(bool)
            candidate_error = edge_error_to_any_future(
                candidate, targets, valid, future
            )
            propagated_error = edge_error_to_any_future(
                propagated, targets, valid, future
            )
            useful = candidate_error <= (
                propagated_error + args.accept_error_tolerance
            )
            feature = prediction["reliability_gate_features"][0].cpu().numpy()
            features.append(feature[eligible].astype(np.float32))
            labels.append(useful[eligible].astype(np.float32))
            counts["eligible"] += int(eligible.sum())
            counts["positive"] += int((useful & eligible).sum())
    if not features:
        raise RuntimeError("No existing-memory visual refresh examples found")
    return np.concatenate(features), np.concatenate(labels), counts


@torch.no_grad()
def evaluate(gate, features, labels, batch_size, device):
    gate.eval()
    logits = []
    for start in range(0, len(features), batch_size):
        value = torch.from_numpy(features[start:start + batch_size]).to(device)
        logits.append(gate(value).squeeze(-1).cpu())
    probability = torch.sigmoid(torch.cat(logits))
    target = torch.from_numpy(labels).bool()
    candidates = []
    for threshold in torch.linspace(0.20, 0.90, 29):
        accepted = probability >= threshold
        true_positive = (accepted & target).sum().float()
        precision = true_positive / accepted.sum().clamp_min(1)
        recall = true_positive / target.sum().clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
        candidates.append((
            float(f1), float(threshold), float(precision), float(recall),
            float(accepted.float().mean()),
        ))
    viable = [item for item in candidates if item[2] >= 0.80]
    return max(viable or candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--extra-dataset-dir", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--validation-trajectories", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--accept-error-tolerance", type=float, default=0.03,
        help="Allow a refresh whose edge error is at most this much worse than memory.",
    )
    parser.add_argument("--seed", type=int, default=8255)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text())
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text())
    config["policy"].update(
        use_regular_gap_prior=False,
        belief_fusion_alpha=0.0,
        use_reliability_write_gate=False,
    )
    policy = build_policy(config, metadata, device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)

    trajectories = sorted(glob.glob(str(args.dataset_dir / "trajectory_*")))
    random.Random(args.seed).shuffle(trajectories)
    validation_dirs = trajectories[:args.validation_trajectories]
    training_dirs = trajectories[args.validation_trajectories:]
    extra_dirs = []
    for directory in args.extra_dataset_dir:
        extra_dirs.extend(sorted(glob.glob(str(directory / "trajectory_*"))))
    training_dirs.extend(extra_dirs)
    component_names = list(metadata["obs_segments"])
    print("collecting train examples from", len(training_dirs), "trajectories", flush=True)
    train_x, train_y, train_counts = collect_examples(
        policy, [Path(path) for path in training_dirs], component_names, device, args
    )
    print("collecting validation examples from", len(validation_dirs), "trajectories", flush=True)
    valid_x, valid_y, valid_counts = collect_examples(
        policy, [Path(path) for path in validation_dirs], component_names, device, args
    )
    print(
        "examples train/validation:", len(train_y), len(valid_y),
        "positive rates:", train_y.mean(), valid_y.mean(), flush=True,
    )

    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    for parameter in policy.reliability_gate.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(policy.reliability_gate.parameters(), lr=args.learning_rate)
    positive_weight = float((1.0 - train_y.mean()) / max(train_y.mean(), 1e-6))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    best_score = -float("inf")

    for epoch in range(1, args.epochs + 1):
        policy.reliability_gate.train()
        order = torch.randperm(len(train_y), generator=generator).numpy()
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            index = order[start:start + args.batch_size]
            feature = torch.from_numpy(train_x[index]).to(device)
            target = torch.from_numpy(train_y[index]).to(device)
            logits = policy.reliability_gate(feature).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=torch.tensor(positive_weight, device=device)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward(); optimizer.step()
            total += float(loss)
        f1, threshold, precision, recall, accepted = evaluate(
            policy.reliability_gate, valid_x, valid_y, args.batch_size, device
        )
        score = f1 + precision + 0.1 * recall
        print(
            f"epoch={epoch:03d} loss={total:.4f} f1={f1:.4f} "
            f"threshold={threshold:.3f} precision={precision:.4f} "
            f"recall={recall:.4f} accepted={accepted:.4f}", flush=True
        )
        if score > best_score:
            best_score = score
            checkpoint["model_state_dict"] = policy.state_dict()
            checkpoint["iter"] = int(checkpoint.get("iter", 25000)) + epoch
            torch.save(checkpoint, output / "model_best.pt")
            config["policy"].update(
                use_reliability_write_gate=True,
                reliability_write_gate_threshold=threshold,
            )
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (output / "best_metrics.json").write_text(json.dumps({
                "epoch": epoch, "f1": f1, "threshold": threshold,
                "precision": precision, "recall": recall,
                "accepted_fraction": accepted,
                "accept_error_tolerance_m": args.accept_error_tolerance,
                "train_counts": train_counts, "validation_counts": valid_counts,
                "train_trajectories": len(training_dirs),
                "extra_train_trajectories": len(extra_dirs),
                "validation_trajectories": len(validation_dirs),
                "split_seed": args.seed,
            }, indent=2) + "\n")


if __name__ == "__main__":
    main()
