"""Create an auditable linear interpolation of two compatible checkpoints."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument(
        "--allow_extrapolation",
        action="store_true",
        help="Explicitly allow alpha outside [0, 1] for a controlled line search.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.allow_extrapolation and not 0.0 <= args.alpha <= 1.0:
        raise ValueError(
            "--alpha must be in [0, 1] unless --allow_extrapolation is set"
        )
    base_path = args.base.expanduser().resolve()
    adapted_path = args.adapted.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path in (base_path, adapted_path):
        raise ValueError("--output must not overwrite an input checkpoint")

    base = torch.load(base_path, map_location="cpu")
    adapted = torch.load(adapted_path, map_location="cpu")
    base_state = base["model_state_dict"]
    adapted_state = adapted["model_state_dict"]
    if list(base_state) != list(adapted_state):
        raise ValueError("Checkpoint model_state_dict keys/order differ")

    interpolated = base_state.__class__()
    changed = []
    alpha = float(args.alpha)
    for name, base_tensor in base_state.items():
        adapted_tensor = adapted_state[name]
        if base_tensor.shape != adapted_tensor.shape:
            raise ValueError("Shape mismatch for {}".format(name))
        if torch.is_floating_point(base_tensor):
            interpolated[name] = torch.lerp(base_tensor, adapted_tensor, alpha)
            if not torch.equal(base_tensor, adapted_tensor):
                changed.append(name)
        else:
            if not torch.equal(base_tensor, adapted_tensor):
                raise ValueError("Non-floating state differs for {}".format(name))
            interpolated[name] = base_tensor.clone()

    output = dict(base)
    output["model_state_dict"] = interpolated
    # Optimizer moments do not correspond to interpolated parameters and must
    # never be resumed as though this were an ordinary training checkpoint.
    output["optimizer_state_dict"] = None
    infos = dict(output.get("infos") or {})
    infos["checkpoint_interpolation"] = {
        "base": str(base_path),
        "base_sha256": sha256(base_path),
        "adapted": str(adapted_path),
        "adapted_sha256": sha256(adapted_path),
        "alpha": alpha,
        "extrapolation": not 0.0 <= alpha <= 1.0,
        "changed_tensor_count": len(changed),
        "changed_tensors": changed,
    }
    output["infos"] = infos

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print("output={}".format(output_path))
    print("sha256={}".format(sha256(output_path)))
    print("changed_tensor_count={}".format(len(changed)))


if __name__ == "__main__":
    main()
