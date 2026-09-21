"""Compose non-overlapping module prefixes from compatible checkpoints."""

import argparse
import hashlib
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_source(specification):
    try:
        prefixes_text, path_text = specification.split("=", 1)
    except ValueError as error:
        raise ValueError("--source must be PREFIX[,PREFIX...]=CHECKPOINT") from error
    prefixes = tuple(
        prefix.strip() for prefix in prefixes_text.split(",") if prefix.strip()
    )
    if not prefixes:
        raise ValueError("--source requires at least one non-empty prefix")
    return prefixes, Path(path_text).expanduser().resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Module prefix list and donor: PREFIX[,PREFIX...]=CHECKPOINT",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_path = args.base.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    parsed_sources = [parse_source(specification) for specification in args.source]
    input_paths = {base_path} | {path for _, path in parsed_sources}
    if output_path in input_paths:
        raise ValueError("--output must not overwrite an input checkpoint")

    base = torch.load(base_path, map_location="cpu")
    base_state = base["model_state_dict"]
    composed_state = base_state.__class__(
        (name, tensor.clone()) for name, tensor in base_state.items()
    )
    assigned = {}
    source_audit = []

    for prefixes, donor_path in parsed_sources:
        donor = torch.load(donor_path, map_location="cpu")
        donor_state = donor["model_state_dict"]
        selected = [
            name for name in base_state if any(name.startswith(p) for p in prefixes)
        ]
        if not selected:
            raise ValueError(
                "No tensors matched prefixes {} in {}".format(prefixes, donor_path)
            )
        donor_selected = [
            name for name in donor_state if any(name.startswith(p) for p in prefixes)
        ]
        missing = sorted(set(selected) - set(donor_selected))
        unexpected = sorted(set(donor_selected) - set(selected))
        if missing or unexpected:
            raise ValueError(
                "Selected state keys differ for {}: missing={}, unexpected={}".format(
                    donor_path,
                    missing,
                    unexpected,
                )
            )
        overlap = sorted(set(selected) & set(assigned))
        if overlap:
            raise ValueError("Source prefixes overlap existing assignments: {}".format(overlap))
        for name in selected:
            if base_state[name].shape != donor_state[name].shape:
                raise ValueError("Shape mismatch for {}".format(name))
            if base_state[name].dtype != donor_state[name].dtype:
                raise ValueError("Dtype mismatch for {}".format(name))
            composed_state[name] = donor_state[name].clone()
            assigned[name] = str(donor_path)
        source_audit.append(
            {
                "checkpoint": str(donor_path),
                "sha256": sha256(donor_path),
                "prefixes": list(prefixes),
                "compatibility_scope": "selected_prefixes",
                "donor_total_tensor_count": len(donor_state),
                "tensor_count": len(selected),
                "tensors": selected,
            }
        )

    output = dict(base)
    output["model_state_dict"] = composed_state
    output["optimizer_state_dict"] = None
    infos = dict(output.get("infos") or {})
    infos["checkpoint_composition"] = {
        "base": str(base_path),
        "base_sha256": sha256(base_path),
        "sources": source_audit,
        "assigned_tensor_count": len(assigned),
    }
    output["infos"] = infos

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print("output={}".format(output_path))
    print("sha256={}".format(sha256(output_path)))
    print("assigned_tensor_count={}".format(len(assigned)))


if __name__ == "__main__":
    main()
