#!/usr/bin/env python3
"""Copy only perception weights from an interval detector into a policy."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--perception", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    base_path = Path(args.base).resolve()
    perception_path = Path(args.perception).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = torch.load(base_path, map_location="cpu")
    perception = torch.load(perception_path, map_location="cpu")
    prefixes = ("visual_gap_interval_head.",)
    copied = 0
    for name, value in perception["model_state_dict"].items():
        if name.startswith(prefixes):
            base["model_state_dict"][name] = value
            copied += 1
    if copied == 0:
        raise RuntimeError("No perception parameters were copied")
    output_path = output_dir / "model_2800.pt"
    torch.save(base, output_path)

    config = json.loads((base_path.parent / "config.json").read_text())
    perception_config = json.loads(
        (perception_path.parent / "config.json").read_text()
    )
    for name in (
        "use_spatial_visual_height_bridge",
        "use_spatial_visual_height_row_bridge",
        "use_spatial_visual_gap_interval_bridge",
        "use_spatial_visual_height_profile_bridge",
        "use_visual_height_bridge",
        "visual_height_near_dilation_rows",
        "visual_height_confidence_threshold",
        "visual_height_frame_age",
    ):
        config["policy"][name] = perception_config["policy"][name]
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print("copied", copied, "tensors to", output_path)


if __name__ == "__main__":
    main()
