#!/usr/bin/env python3
"""Create train/held-out symlink views with disjoint physical geometries."""

import argparse
import json
import os
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

from validate_multi_gap_supervision import (
    fingerprint_text,
    geometry_fingerprint,
    trajectory_chunk_paths,
    trajectory_directories,
)


def trajectory_length(directory):
    return trajectory_chunk_paths(directory)[-1][1]


def trajectory_outcome(directory):
    """Read the terminal flags from the final contiguous trajectory chunk."""

    final_chunk = trajectory_chunk_paths(directory)[-1][2]
    with final_chunk.open("rb") as stream:
        data = pickle.load(stream)
    dones = data["dones"].reshape(-1).astype(bool)
    successes = data.get("successes")
    timeouts = data.get("timeouts")
    if not dones[-1]:
        raise ValueError("{} does not end with done=True".format(directory))
    if successes is not None and successes.reshape(-1).astype(bool)[-1]:
        return "success"
    if timeouts is not None and timeouts.reshape(-1).astype(bool)[-1]:
        return "timeout"
    return "failure"


def trajectory_geometry_fingerprint(directory):
    """Read the first chunk; physical widths/spacings/depths are episode-static."""

    first_chunk = trajectory_chunk_paths(directory)[0][2]
    with first_chunk.open("rb") as stream:
        data = pickle.load(stream)
    required = ("aux_gap_geometry_gt", "aux_gap_valid_gt")
    missing = [name for name in required if name not in data]
    if missing:
        raise KeyError("{} is missing {}".format(first_chunk, missing))
    return fingerprint_text(
        geometry_fingerprint(
            data["aux_gap_geometry_gt"],
            data["aux_gap_valid_gt"].astype(bool),
        )
    )


def choose_heldout_groups(groups, target_trajectories, seed):
    """Find a deterministic group subset nearest the requested trajectory count."""

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    maximum_group = max(len(groups[key]) for key in keys)
    limit = min(
        sum(len(groups[key]) for key in keys) - 1,
        target_trajectories + maximum_group,
    )
    # sum -> tuple(group keys). Group count is small (128 in the compact set),
    # so bounded subset-sum gives a closer split than a greedy prefix.
    choices = {0: ()}
    for key in keys:
        size = len(groups[key])
        for current, selected in sorted(choices.items(), reverse=True):
            candidate = current + size
            if candidate <= limit and candidate not in choices:
                choices[candidate] = selected + (key,)
    candidates = [count for count in choices if 0 < count < sum(map(len, groups.values()))]
    if not candidates:
        raise RuntimeError("Unable to choose a non-empty geometry-held-out split")
    best_count = min(
        candidates,
        key=lambda count: (
            abs(count - target_trajectories),
            count < target_trajectories,
            count,
        ),
    )
    return set(choices[best_count])


def choose_heldout_group_count(groups, target_groups, seed):
    """Choose an exact number of physical geometries deterministically."""

    keys = sorted(groups)
    if not 0 < target_groups < len(keys):
        raise ValueError(
            "heldout_groups must be in [1, {}]".format(len(keys) - 1)
        )
    random.Random(seed).shuffle(keys)
    return set(keys[:target_groups])


def make_view(
    source,
    target,
    trajectories,
    fingerprints,
    metadata,
    split_name,
    seed,
):
    target.mkdir(parents=True, exist_ok=False)
    total_timesteps = 0
    outcomes = Counter()
    for trajectory in trajectories:
        link = target / trajectory.name
        link.symlink_to(
            os.path.relpath(trajectory, target),
            target_is_directory=True,
        )
        total_timesteps += trajectory_length(trajectory)
        outcomes[trajectory_outcome(trajectory)] += 1
    group_ids = sorted({fingerprints[path.name] for path in trajectories})
    gap_slots = int(
        metadata.get("auxiliary_supervision", {})
        .get("spec", {})
        .get("max_gap_slots", 0)
    )
    if gap_slots < 1:
        raise ValueError("metadata has no valid max_gap_slots")
    fingerprint_fields = (
        ["gap{}_width_m".format(index) for index in range(1, gap_slots + 1)]
        + ["platform{}_m".format(index) for index in range(1, gap_slots)]
        + ["gap{}_depth_m".format(index) for index in range(1, gap_slots + 1)]
    )
    split_metadata = dict(metadata)
    successful = int(outcomes["success"])
    failed = int(len(trajectories) - successful)
    split_metadata.update({
        "total_trajectories": len(trajectories),
        "retained_complete_trajectories": len(trajectories),
        "total_timesteps": total_timesteps,
        "attempted_trajectories": len(trajectories),
        "successful_trajectories": successful,
        "failed_trajectories": failed,
        "success_rate": successful / max(len(trajectories), 1),
        "termination_reasons": {
            "reached_success_position": successful,
            "timeout_or_border_before_success": int(outcomes["timeout"]),
            "fall_or_safety_termination": int(outcomes["failure"]),
        },
        "split_outcome_counts": dict(sorted(outcomes.items())),
        "dataset_split": split_name,
        "dataset_split_strategy": "disjoint_physical_geometry",
        "dataset_split_seed": seed,
        "dataset_source": str(source.resolve()),
        "trajectory_ids": [trajectory.name for trajectory in trajectories],
        "geometry_group_count": len(group_ids),
        "geometry_group_ids": group_ids,
        "geometry_fingerprint_fields": fingerprint_fields,
    })
    # These counters describe the unsplit source and would be misleading in a
    # split view. Geometry-level coverage remains explicit in group_ids and in
    # the top-level split report.
    for source_only_key in (
        "attempted_terrain_profiles",
        "successful_terrain_profiles",
        "attempted_obstacle_parameter_bins",
        "successful_obstacle_parameter_bins",
        "attempted_gap_bins",
        "successful_gap_bins",
    ):
        split_metadata.pop(source_only_key, None)
    # Observation components are concatenated in metadata insertion order by
    # RolloutDataset.  Sorting nested JSON keys silently changes the policy
    # input schema even though the total observation size remains unchanged.
    with (target / "metadata.json").open("w") as stream:
        json.dump(split_metadata, stream, indent=2)
    return total_timesteps, group_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--heldout",
        type=int,
        default=200,
        help="Desired held-out trajectory count; whole geometry groups are kept intact.",
    )
    parser.add_argument(
        "--heldout-groups",
        type=int,
        default=None,
        help=(
            "Hold out exactly this many physical-geometry groups. When set, "
            "it takes precedence over --heldout trajectory-count matching."
        ),
    )
    parser.add_argument("--seed", type=int, default=8240)
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    with (source / "metadata.json").open() as stream:
        metadata = json.load(stream)
    trajectories = trajectory_directories(source)
    if not 0 < args.heldout < len(trajectories):
        raise ValueError("heldout must leave at least one train trajectory")

    groups = defaultdict(list)
    fingerprints = {}
    for index, trajectory in enumerate(trajectories, 1):
        fingerprint = trajectory_geometry_fingerprint(trajectory)
        groups[fingerprint].append(trajectory)
        fingerprints[trajectory.name] = fingerprint
        if index % 250 == 0 or index == len(trajectories):
            print(
                "[SPLIT] fingerprinted={}/{} groups={}".format(
                    index, len(trajectories), len(groups)
                ),
                flush=True,
            )

    if args.heldout_groups is None:
        heldout_group_ids = choose_heldout_groups(
            groups, args.heldout, args.seed
        )
    else:
        heldout_group_ids = choose_heldout_group_count(
            groups, args.heldout_groups, args.seed
        )
    heldout = sorted(
        (
            trajectory
            for group_id in heldout_group_ids
            for trajectory in groups[group_id]
        ),
        key=lambda path: int(path.name.split("_")[-1]),
    )
    train = sorted(
        (
            trajectory
            for group_id, members in groups.items()
            if group_id not in heldout_group_ids
            for trajectory in members
        ),
        key=lambda path: int(path.name.split("_")[-1]),
    )
    train_group_ids = {fingerprints[path.name] for path in train}
    actual_heldout_group_ids = {fingerprints[path.name] for path in heldout}
    overlap = sorted(train_group_ids & actual_heldout_group_ids)
    if overlap:
        raise RuntimeError("Geometry leakage before writing split: {}".format(overlap))

    output.mkdir(parents=True, exist_ok=False)
    train_frames, train_groups = make_view(
        source, output / "train", train, fingerprints, metadata, "train", args.seed
    )
    heldout_frames, heldout_groups = make_view(
        source,
        output / "heldout",
        heldout,
        fingerprints,
        metadata,
        "heldout",
        args.seed,
    )
    report = {
        "source": str(source),
        "output": str(output),
        "seed": args.seed,
        "strategy": "disjoint_physical_geometry",
        "source_trajectories": len(trajectories),
        "source_geometry_groups": len(groups),
        "train_trajectories": len(train),
        "train_frames": train_frames,
        "train_geometry_groups": len(train_groups),
        "heldout_target_trajectories": (
            args.heldout if args.heldout_groups is None else None
        ),
        "heldout_target_geometry_groups": args.heldout_groups,
        "heldout_trajectories": len(heldout),
        "heldout_frames": heldout_frames,
        "heldout_geometry_groups": len(heldout_groups),
        "geometry_group_overlap": overlap,
        "geometry_leakage": bool(overlap),
        "split_pass": not overlap and len(train) + len(heldout) == len(trajectories),
    }
    with (output / "split_report.json").open("w") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["split_pass"]:
        raise RuntimeError("Geometry-grouped split failed its self-audit")


if __name__ == "__main__":
    main()
