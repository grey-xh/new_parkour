#!/usr/bin/env python3
"""Aggregate multi-seed Go2 Leap evaluation ``summary.json`` files."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _checkpoint_iteration(summary):
    stem = Path(summary["checkpoint"]).stem
    try:
        return int(stem.rsplit("_", 1)[-1])
    except ValueError:
        return -1


def _empty_group():
    return {
        "episodes": 0,
        "successes": 0,
        "seeds": set(),
        "termination_reasons": Counter(),
        "gap_bins": defaultdict(lambda: {"episodes": 0, "successes": 0}),
        "sources": [],
    }


def aggregate(root):
    groups = defaultdict(_empty_group)
    files = sorted(root.rglob("summary.json"))
    if not files:
        raise FileNotFoundError("No summary.json files found under {}".format(root))

    for path in files:
        with path.open("r") as f:
            summary = json.load(f)
        checkpoint = _checkpoint_iteration(summary)
        mode = summary.get("mode", "unknown")
        key = (checkpoint, mode)
        group = groups[key]
        group["episodes"] += int(summary.get("completed_episodes", 0))
        group["successes"] += int(summary.get("successes", 0))
        group["seeds"].add(summary.get("seed"))
        group["termination_reasons"].update(
            summary.get("termination_reasons", {})
        )
        for bin_name, stats in summary.get("gap_bins", {}).items():
            group["gap_bins"][bin_name]["episodes"] += int(
                stats.get("episodes", 0)
            )
            group["gap_bins"][bin_name]["successes"] += int(
                stats.get("successes", 0)
            )
        group["sources"].append(str(path))

    output = []
    for (checkpoint, mode), group in sorted(groups.items()):
        episodes = group["episodes"]
        successes = group["successes"]
        bins = {}
        for name, stats in sorted(group["gap_bins"].items()):
            bin_episodes = stats["episodes"]
            bins[name] = {
                **stats,
                "success_rate": (
                    stats["successes"] / bin_episodes
                    if bin_episodes else 0.0
                ),
            }
        nonempty_rates = [
            stats["success_rate"] for stats in bins.values()
            if stats["episodes"] > 0
        ]
        output.append({
            "checkpoint_iteration": checkpoint,
            "mode": mode,
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes if episodes else 0.0,
            "seed_count": len(group["seeds"]),
            "seeds": sorted(
                group["seeds"],
                key=lambda value: (value is None, value),
            ),
            "worst_gap_bin_success_rate": (
                min(nonempty_rates) if nonempty_rates else None
            ),
            "gap_bins": bins,
            "termination_reasons": dict(group["termination_reasons"]),
            "sources": group["sources"],
        })
    return output


def print_table(results):
    header = (
        "checkpoint",
        "mode",
        "seeds",
        "episodes",
        "success",
        "worst gap bin",
    )
    rows = [header]
    for result in results:
        worst = result["worst_gap_bin_success_rate"]
        rows.append((
            str(result["checkpoint_iteration"]),
            result["mode"],
            str(result["seed_count"]),
            str(result["episodes"]),
            "{:.2f}%".format(result["success_rate"] * 100.0),
            "-" if worst is None else "{:.2f}%".format(worst * 100.0),
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    for row_index, row in enumerate(rows):
        print("  ".join(
            value.ljust(widths[i]) for i, value in enumerate(row)
        ))
        if row_index == 0:
            print("  ".join("-" * width for width in widths))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        type=Path,
        help="Directory containing evaluation summary.json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional aggregate JSON output path.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    results = aggregate(root)
    print_table(results)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w") as f:
            json.dump(results, f, indent=2)
        print("aggregate:", output)


if __name__ == "__main__":
    main()
