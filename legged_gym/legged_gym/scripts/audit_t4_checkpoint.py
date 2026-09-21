"""Verify alpha-zero T4 checkpoint freezing and module updates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


PROTECTED_PREFIXES = (
    "encoders.0.", "memory_s.", "state_estimator.", "memory_a.",
    "actor.", "belief_adapter.",
)
TTBE_MODULES = (
    "dedicated_visual_gap_observer",
    "temporal_gap_geometry_observer",
    "ego_motion_head",
    "contact_state_head",
    "base_height_head",
    "depth_quality_head",
    "dynamic_gate_encoder",
    "reliability_gate",
)


def digest(tensor):
    value = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    before_checkpoint = torch.load(args.before, map_location="cpu")
    after_checkpoint = torch.load(args.after, map_location="cpu")
    before = before_checkpoint["model_state_dict"]
    after = after_checkpoint["model_state_dict"]
    if set(before) != set(after):
        raise RuntimeError("Checkpoint state_dict key sets differ")

    protected = [
        name for name in before
        if name == "std" or name.startswith(PROTECTED_PREFIXES)
    ]
    protected_changed = [
        name for name in protected if not torch.equal(before[name], after[name])
    ]
    module_results = {}
    for module in TTBE_MODULES:
        names = [name for name in before if name.startswith(module + ".")]
        module_results[module] = {
            "tensor_count": len(names),
            "changed_tensor_count": sum(
                not torch.equal(before[name], after[name]) for name in names
            ),
            "all_finite": all(torch.isfinite(after[name]).all() for name in names),
            "max_abs_change": max(
                (after[name] - before[name]).abs().max().item()
                for name in names
            ) if names else None,
        }

    alpha_before = float(before["belief_fusion_alpha"].item())
    alpha_after = float(after["belief_fusion_alpha"].item())
    adapter_output_names = (
        "belief_adapter.model.2.weight",
        "belief_adapter.model.2.bias",
    )
    adapter_zero_output = all(
        name in after and torch.count_nonzero(after[name]).item() == 0
        for name in adapter_output_names
    )
    passed = (
        not protected_changed
        and alpha_before == 0.0 and alpha_after == 0.0
        and adapter_zero_output
        and all(
            result["tensor_count"] > 0
            and result["changed_tensor_count"] > 0
            and result["all_finite"]
            for result in module_results.values()
        )
    )
    report = {
        "before": str(Path(args.before).resolve()),
        "after": str(Path(args.after).resolve()),
        "before_iteration": int(before_checkpoint.get("iter", -1)),
        "after_iteration": int(after_checkpoint.get("iter", -1)),
        "protected_tensor_count": len(protected),
        "protected_changed": protected_changed,
        "protected_hashes": {
            name: {"before": digest(before[name]), "after": digest(after[name])}
            for name in protected
        },
        "ttbe_modules": module_results,
        "belief_fusion_alpha": {"before": alpha_before, "after": alpha_after},
        "belief_adapter_zero_output_initialization": adapter_zero_output,
        "passed": passed,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
