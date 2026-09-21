#!/usr/bin/env python3
"""Create a metadata-correct symlink view of selected rollout trajectories."""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np


CHUNK_RE = re.compile(r"^traj_(\d+)_(\d+)\.pickle$")


def chunk_range(path):
    match = CHUNK_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Invalid trajectory chunk filename: {path}")
    return tuple(map(int, match.groups()))


def classify_trajectory(trajectory_dir):
    chunks = sorted(trajectory_dir.glob("traj_*.pickle"), key=chunk_range)
    if not chunks:
        return None, 0
    expected_start = 0
    for chunk in chunks:
        start, stop = chunk_range(chunk)
        if start != expected_start:
            raise ValueError(
                f"Non-contiguous chunks in {trajectory_dir}: "
                f"expected {expected_start}, got {start}"
            )
        expected_start = stop
    with chunks[-1].open("rb") as file:
        final_data = pickle.load(file)
    dones = np.asarray(final_data["dones"]).reshape(-1).astype(bool)
    successes = np.asarray(
        final_data.get("successes", np.zeros_like(dones))
    ).reshape(-1).astype(bool)
    timeouts = np.asarray(
        final_data.get("timeouts", np.zeros_like(dones))
    ).reshape(-1).astype(bool)
    if not dones[-1]:
        outcome = "partial"
    elif successes[-1]:
        outcome = "success"
    elif timeouts[-1]:
        outcome = "timeout"
    else:
        outcome = "other_complete"
    return outcome, expected_start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--outcome",
        action="append",
        choices=("success", "timeout", "other_complete", "partial"),
        required=True,
        help="Outcome to include; repeat to select multiple outcomes.",
    )
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    destination = args.destination.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(
            f"Destination must be absent or empty: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    selected_outcomes = set(args.outcome)
    selected = []
    counts = {}
    total_timesteps = 0
    trajectory_dirs = sorted(
        source.glob("trajectory_*"),
        key=lambda path: int(path.name.split("_")[-1]),
    )
    for trajectory_dir in trajectory_dirs:
        outcome, timesteps = classify_trajectory(trajectory_dir)
        if outcome is None:
            continue
        counts[outcome] = counts.get(outcome, 0) + 1
        if outcome in selected_outcomes:
            selected.append(trajectory_dir)
            total_timesteps += timesteps

    for trajectory_dir in selected:
        (destination / trajectory_dir.name).symlink_to(
            trajectory_dir.resolve(),
            target_is_directory=True,
        )

    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["filtered_from"] = str(source)
    metadata["filtered_outcomes"] = sorted(selected_outcomes)
    metadata["source_outcome_counts"] = counts
    metadata["total_trajectories"] = len(selected)
    metadata["total_timesteps"] = total_timesteps
    (destination / "metadata.json").write_text(
        json.dumps(metadata, indent=4) + "\n"
    )
    print(f"source: {source}")
    print(f"destination: {destination}")
    print(f"source outcome counts: {counts}")
    print(f"selected trajectories: {len(selected)}")
    print(f"selected timesteps: {total_timesteps}")


if __name__ == "__main__":
    main()
