"""Visualize rollout pickle files produced by collect.py.

Example:
  python legged_gym/scripts/visualize_rollout_pickle.py \
    --pickle logs/go2_distill_trajs/<run>/trajectory_0/traj_000000_000256.pickle
"""
import argparse
import json
import os
import os.path as osp
import pickle

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find_metadata_path(pickle_path):
    cur = osp.abspath(osp.dirname(pickle_path))
    for _ in range(4):
        candidate = osp.join(cur, "metadata.json")
        if osp.exists(candidate):
            return candidate
        parent = osp.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def normalize_depth(depth):
    depth = depth.astype(np.float32)
    if depth.dtype == np.uint8 or depth.max(initial=0) > 3.0:
        depth = depth / 255.0
    return depth


def infer_depth_shape(depth, metadata):
    candidates = []

    shape = metadata.get("obs_segments", {}).get("forward_depth")
    if shape is not None:
        candidates.append(tuple(int(v) for v in shape))

    camera_cfg = metadata.get("config", {}).get("sensor", {}).get("forward_camera", {})
    for key in ("output_resolution", "resized_resolution", "resolution"):
        resolution = camera_cfg.get(key)
        if resolution is not None and len(resolution) == 2:
            candidates.append((1, int(resolution[0]), int(resolution[1])))

    flat_size = int(depth.shape[1])
    for shape in candidates:
        if int(np.prod(shape)) == flat_size:
            return shape

    common_shapes = [(1, 48, 64), (1, 60, 80), (1, 64, 64), (1, 120, 160)]
    for shape in common_shapes:
        if int(np.prod(shape)) == flat_size:
            print(f"warning: metadata depth shape does not match data; inferred forward_depth shape {shape}")
            return shape

    side = int(np.sqrt(flat_size))
    if side * side == flat_size:
        print(f"warning: metadata depth shape does not match data; inferred square forward_depth shape {(1, side, side)}")
        return (1, side, side)

    raise ValueError(
        "Cannot infer forward_depth shape. "
        f"obs_forward_depth has {flat_size} values per frame; candidates from metadata were {candidates}."
    )


def get_depth_frames(data, metadata):
    if "obs_forward_depth" not in data:
        return None

    depth = data["obs_forward_depth"]
    channels, height, width = infer_depth_shape(depth, metadata)
    depth = normalize_depth(depth)
    depth = depth.reshape(depth.shape[0], channels, height, width)
    return depth[:, 0]


def get_height_maps(data):
    privileged = data.get("privileged_observations")
    if privileged is None or privileged.shape[-1] < 48 + 21 * 11:
        return None
    height = privileged[:, -21 * 11:]
    return height.reshape(height.shape[0], 21, 11)


def save_depth_sheet(depth, out_path, frames):
    frame_ids = np.linspace(0, depth.shape[0] - 1, min(frames, depth.shape[0]), dtype=int)
    cols = min(8, len(frame_ids))
    rows = int(np.ceil(len(frame_ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 1.7), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, frame_i in zip(axes.ravel(), frame_ids):
        ax.imshow(depth[frame_i], cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"t={frame_i}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_height_sheet(height_maps, out_path, frames):
    frame_ids = np.linspace(0, height_maps.shape[0] - 1, min(frames, height_maps.shape[0]), dtype=int)
    cols = min(8, len(frame_ids))
    rows = int(np.ceil(len(frame_ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.7), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, frame_i in zip(axes.ravel(), frame_ids):
        ax.imshow(height_maps[frame_i], cmap="coolwarm")
        ax.set_title(f"t={frame_i}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_depth_gif(depth, out_path, every):
    frames = []
    for frame in depth[::every]:
        image = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        frames.append(image)
    imageio.mimsave(out_path, frames, duration=0.08)


def save_curves(data, out_path):
    actions = data.get("actions")
    rewards = data.get("rewards")
    dones = data.get("dones")
    if actions is None:
        return

    t = np.arange(actions.shape[0])
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(t, actions)
    axes[0].set_ylabel("actions")
    axes[0].grid(True, alpha=0.25)

    if rewards is not None:
        axes[1].plot(t, rewards.reshape(-1), color="tab:green")
        axes[1].set_ylabel("reward")
        axes[1].grid(True, alpha=0.25)

    if dones is not None:
        done_ids = np.flatnonzero(dones.reshape(-1) > 0)
        axes[2].plot(t, dones.reshape(-1), color="tab:red")
        for done_i in done_ids:
            axes[2].axvline(done_i, color="tab:red", alpha=0.25)
        axes[2].set_ylabel("done")
        axes[2].grid(True, alpha=0.25)

    axes[-1].set_xlabel("timestep")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def print_summary(data, metadata, pickle_path):
    print(f"pickle: {pickle_path}")
    print(f"timesteps: {next(iter(data.values())).shape[0]}")
    print("keys:")
    for key, value in data.items():
        if hasattr(value, "shape"):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}, min={np.min(value):.4g}, max={np.max(value):.4g}")
        else:
            print(f"  {key}: {type(value)}")
    if metadata:
        print("obs_segments:")
        for key, value in metadata.get("obs_segments", {}).items():
            print(f"  {key}: {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pickle", required=True, help="Path to traj_*.pickle")
    parser.add_argument("--out_dir", default=None, help="Directory for visualization outputs")
    parser.add_argument("--frames", type=int, default=32, help="Number of frames in contact sheets")
    parser.add_argument("--gif_every", type=int, default=2, help="Use every Nth depth frame in the gif")
    args = parser.parse_args()

    pickle_path = osp.abspath(args.pickle)
    out_dir = args.out_dir or osp.join(osp.dirname(pickle_path), "viz_" + osp.splitext(osp.basename(pickle_path))[0])
    os.makedirs(out_dir, exist_ok=True)

    metadata = {}
    metadata_path = find_metadata_path(pickle_path)
    if metadata_path is not None:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    print_summary(data, metadata, pickle_path)

    depth = get_depth_frames(data, metadata)
    if depth is not None:
        save_depth_sheet(depth, osp.join(out_dir, "forward_depth_sheet.png"), args.frames)
        save_depth_gif(depth, osp.join(out_dir, "forward_depth.gif"), max(1, args.gif_every))

    height_maps = get_height_maps(data)
    if height_maps is not None:
        save_height_sheet(height_maps, osp.join(out_dir, "height_measurements_sheet.png"), args.frames)

    save_curves(data, osp.join(out_dir, "actions_rewards_dones.png"))
    print(f"saved visualizations to: {out_dir}")


if __name__ == "__main__":
    main()
