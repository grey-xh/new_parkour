#!/usr/bin/env python3
"""Measure the camera-information window between two compact Gap events."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def _flag(row, name):
    value = row.get(name, "")
    return bool(value) and float(value) > 0.5


def _number(row, name, default=float("nan")):
    value = row.get(name, "")
    return default if value == "" else float(value)


def analyze_episode(rows):
    rows.sort(key=lambda row: int(row["global_step"]))
    takeoff1 = touchdown1 = takeoff2 = None
    previous_grounded = True
    airborne1_seen = False

    for index, row in enumerate(rows):
        contacts = sum(
            _flag(row, "contact_gt_foot_{}".format(foot))
            for foot in range(4)
        )
        grounded = contacts >= 2
        gap0_near = _number(row, "gap_0_gt_near_x")
        gap0_far = _number(row, "gap_0_gt_far_x")
        gap1_near = _number(row, "gap_1_gt_near_x")

        if (
            takeoff1 is None
            and previous_grounded
            and not grounded
            and -0.40 <= gap0_near <= 1.25
        ):
            takeoff1 = index
            airborne1_seen = True
        elif (
            airborne1_seen
            and touchdown1 is None
            and not previous_grounded
            and grounded
            and gap0_far <= 0.20
            and gap1_near >= -0.15
        ):
            touchdown1 = index
        elif (
            touchdown1 is not None
            and takeoff2 is None
            and previous_grounded
            and not grounded
            and -0.30 <= gap1_near <= 1.25
        ):
            takeoff2 = index
            break
        previous_grounded = grounded

    event_complete = all(
        event is not None for event in (takeoff1, touchdown1, takeoff2)
    )
    if not event_complete:
        return {
            "event_complete": False,
            "takeoff1": takeoff1,
            "touchdown1": touchdown1,
            "takeoff2": takeoff2,
        }

    pre_rows = rows[:takeoff1 + 1]
    platform_rows = rows[touchdown1:takeoff2]
    pre_gap2_camera_opportunities = sum(
        _flag(row, "observed_new_frame")
        and _flag(row, "gap_1_visible_gt")
        and 0.15 <= _number(row, "gap_1_gt_near_x") <= 2.5
        for row in pre_rows
    )
    delivered_platform_frames = sum(
        _flag(row, "observed_new_frame") for row in platform_rows
    )
    control_steps = takeoff2 - touchdown1
    return {
        "event_complete": True,
        "takeoff1": takeoff1,
        "touchdown1": touchdown1,
        "takeoff2": takeoff2,
        "platform_control_steps": control_steps,
        "platform_duration_s": 0.02 * control_steps,
        "delivered_new_frames_touchdown1_to_takeoff2": (
            delivered_platform_frames
        ),
        "pre_gap1_takeoff_gap2_camera_opportunities": (
            pre_gap2_camera_opportunities
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    audit_path = args.evaluation_dir / "module_audit.csv"
    if not audit_path.is_file():
        raise FileNotFoundError(audit_path)

    episodes = defaultdict(list)
    with audit_path.open(newline="") as file:
        for row in csv.DictReader(file):
            key = (int(row["env_id"]), int(row["env_episode"]))
            episodes[key].append(row)
    records = []
    for (env_id, env_episode), rows in sorted(episodes.items()):
        record = analyze_episode(rows)
        record.update(env_id=env_id, env_episode=env_episode)
        records.append(record)

    complete = [record for record in records if record["event_complete"]]
    zero_frame = [
        record for record in complete
        if record["delivered_new_frames_touchdown1_to_takeoff2"] == 0
    ]
    pre_observed = [
        record for record in complete
        if record["pre_gap1_takeoff_gap2_camera_opportunities"] >= 2
    ]
    summary = {
        "evaluation_dir": str(args.evaluation_dir.resolve()),
        "episodes_with_audit_rows": len(records),
        "complete_touchdown_takeoff_sequences": len(complete),
        "event_complete_rate": len(complete) / max(len(records), 1),
        "zero_delivered_platform_frame_rate": len(zero_frame) / max(len(complete), 1),
        "two_pre_gap2_camera_opportunity_rate": len(pre_observed) / max(len(complete), 1),
        "mean_platform_duration_s": (
            sum(record["platform_duration_s"] for record in complete)
            / max(len(complete), 1)
        ),
        "acceptance": {
            "requires_complete_sequences": 20,
            "max_delivered_platform_frames": 1,
            "target_delivered_platform_frames": 0,
            "min_pre_gap2_camera_opportunities": 2,
            "passed": bool(
                len(complete) >= 20
                and all(
                    record["delivered_new_frames_touchdown1_to_takeoff2"] <= 1
                    for record in complete
                )
                and len(pre_observed) / len(complete) >= 0.95
            ) if complete else False,
        },
        "episodes": records,
    }
    output = args.output or args.evaluation_dir / "compact_spacing_audit.json"
    with output.open("w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps({key: value for key, value in summary.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
