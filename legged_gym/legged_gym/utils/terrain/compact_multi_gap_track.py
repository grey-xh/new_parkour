"""BarrierTrack variant containing an entire compact gap sequence in one block."""

import numpy as np
import torch

from isaacgym.terrain_utils import convert_heightfield_to_trimesh

from legged_gym.utils.terrain.barrier_track import BarrierTrack


def required_sequence_block_length(
    num_gaps,
    max_gap_width,
    gap_spacing,
    initial_offset=0.4,
    landing_length=0.8,
):
    """Return the minimum block length which fits every sampled sequence."""
    if num_gaps < 1:
        raise ValueError("num_gaps must be positive")
    if isinstance(gap_spacing, (tuple, list)):
        if len(gap_spacing) != 2:
            raise ValueError("gap_spacing range must contain [minimum, maximum]")
        min_spacing, max_spacing = map(float, gap_spacing)
        if min_spacing > max_spacing:
            raise ValueError("gap_spacing minimum must not exceed maximum")
    else:
        min_spacing = max_spacing = float(gap_spacing)
    if min(float(max_gap_width), min_spacing, float(initial_offset), float(landing_length)) < 0.0:
        raise ValueError("compact-gap lengths must be non-negative")
    return (
        float(initial_offset)
        + int(num_gaps) * float(max_gap_width)
        + (int(num_gaps) - 1) * max_spacing
        + float(landing_length)
    )


class CompactMultiGapTrack(BarrierTrack):
    """Generate N independently sampled gaps separated by exact flat platforms.

    A normal ``BarrierTrack`` stores one obstacle in each equally sized block.
    That representation cannot keep the edge-to-edge platform length fixed when
    gap widths are sampled independently.  This class stores the complete gap
    sequence in one obstacle block and exposes its true geometry to the task.
    """

    def __init__(self, cfg, num_robots):
        super().__init__(cfg, num_robots)
        leap_cfg = self.track_kwargs["leap"]
        self.sequence_count = int(leap_cfg.get("sequence_count", 2))
        spacing_cfg = leap_cfg.get("sequence_spacing", 0.4)
        if isinstance(spacing_cfg, (tuple, list)):
            if len(spacing_cfg) != 2:
                raise ValueError(
                    "leap.sequence_spacing must be a scalar or [minimum, maximum]"
                )
            self.sequence_spacing_range = tuple(map(float, spacing_cfg))
        else:
            spacing = float(spacing_cfg)
            self.sequence_spacing_range = (spacing, spacing)
        if (
            self.sequence_spacing_range[0] < 0.0
            or self.sequence_spacing_range[0] > self.sequence_spacing_range[1]
        ):
            raise ValueError("invalid leap.sequence_spacing range")
        self.sequence_spacing = spacing_cfg
        self.sequence_spacing_compact_probability = float(
            leap_cfg.get("sequence_spacing_compact_probability", 0.0)
        )
        compact_range = leap_cfg.get("sequence_spacing_compact_range", None)
        if compact_range is None:
            self.sequence_spacing_compact_range = None
        else:
            if not isinstance(compact_range, (tuple, list)) or len(compact_range) != 2:
                raise ValueError(
                    "leap.sequence_spacing_compact_range must be [minimum, maximum]"
                )
            self.sequence_spacing_compact_range = tuple(map(float, compact_range))
            compact_min, compact_max = self.sequence_spacing_compact_range
            spacing_min, spacing_max = self.sequence_spacing_range
            if not spacing_min <= compact_min <= compact_max <= spacing_max:
                raise ValueError(
                    "sequence_spacing_compact_range must lie inside sequence_spacing"
                )
        if not 0.0 <= self.sequence_spacing_compact_probability <= 1.0:
            raise ValueError(
                "sequence_spacing_compact_probability must be in [0, 1]"
            )
        self.sequence_initial_offset = float(
            leap_cfg.get("sequence_initial_offset", 0.4)
        )
        self.sequence_landing_length = float(
            leap_cfg.get("sequence_landing_length", 0.8)
        )
        if self.sequence_count < 1:
            raise ValueError("CompactMultiGapTrack requires at least one gap")
        if self.track_kwargs["options"] != ["leap"]:
            raise ValueError(
                "CompactMultiGapTrack supports exactly options=['leap']"
            )
        if self.track_kwargs["n_obstacles_per_track"] != 1:
            raise ValueError(
                "CompactMultiGapTrack uses one sequence obstacle block"
            )

        width_cfg = leap_cfg["length"]
        max_width = max(width_cfg) if isinstance(width_cfg, (tuple, list)) else width_cfg
        required = required_sequence_block_length(
            self.sequence_count,
            max_width,
            self.sequence_spacing,
            self.sequence_initial_offset,
            self.sequence_landing_length,
        )
        if self.track_kwargs["track_block_length"] + 1e-6 < required:
            raise ValueError(
                "track_block_length {:.3f} m is shorter than the {:.3f} m "
                "required by the compact sequence".format(
                    self.track_kwargs["track_block_length"], required
                )
            )
        self._active_track_index = None

    def initialize_track_info_buffer(self):
        super().initialize_track_info_buffer()
        shape = (self.cfg.num_rows, self.cfg.num_cols, self.sequence_count)
        self.compact_gap_near_map = torch.zeros(
            shape, dtype=torch.float32, device=self.device
        )
        self.compact_gap_far_map = torch.zeros_like(self.compact_gap_near_map)
        self.compact_gap_width_map = torch.zeros_like(self.compact_gap_near_map)
        self.compact_gap_depth_map = torch.zeros_like(self.compact_gap_near_map)

    def add_track_to_sim(self, track_origin_px, row_idx=None, col_idx=None):
        self._active_track_index = (row_idx, col_idx)
        try:
            return super().add_track_to_sim(
                track_origin_px, row_idx=row_idx, col_idx=col_idx
            )
        finally:
            self._active_track_index = None

    def _sample_gap_width(self, difficulty):
        width_cfg = self.track_kwargs["leap"]["length"]
        if isinstance(width_cfg, (tuple, list)):
            if difficulty is None:
                width = np.random.uniform(*width_cfg)
            else:
                width = (1.0 - difficulty) * width_cfg[0] + difficulty * width_cfg[1]
        else:
            width = width_cfg
        width_px = max(1, int(round(float(width) / self.cfg.horizontal_scale)))
        return width_px, width_px * self.cfg.horizontal_scale

    def _sample_gap_depth(self):
        depth_cfg = self.track_kwargs["leap"]["depth"]
        if isinstance(depth_cfg, (tuple, list)):
            return float(np.random.uniform(*depth_cfg))
        return float(depth_cfg)

    def _sample_sequence_spacing(self):
        """Sample one platform length independently for each adjacent gap pair."""
        spacing_range = self.sequence_spacing_range
        if (
            self.sequence_spacing_compact_range is not None
            and np.random.random() < self.sequence_spacing_compact_probability
        ):
            spacing_range = self.sequence_spacing_compact_range
        scale = float(self.cfg.horizontal_scale)
        if spacing_range[0] == spacing_range[1]:
            return round(spacing_range[0] / scale) * scale
        # Sample directly on the physical heightfield grid.  This keeps the
        # geometry tensors used by rewards identical to the collision mesh and
        # also guarantees that quantization cannot escape the requested range.
        min_px = int(np.ceil(spacing_range[0] / scale - 1.0e-9))
        max_px = int(np.floor(spacing_range[1] / scale + 1.0e-9))
        if min_px > max_px:
            raise ValueError(
                "sequence spacing range contains no value on the terrain grid"
            )
        return int(np.random.randint(min_px, max_px + 1)) * scale

    def get_leap_track(
        self,
        wall_thickness,
        trimesh_template,
        heightfield_template,
        difficulty=None,
        heightfield_noise=None,
        virtual=False,
        start_offset=None,
    ):
        if start_offset is not None:
            raise ValueError(
                "CompactMultiGapTrack positions its sequence internally; "
                "leap.gap_spacing must be None"
            )
        if self._active_track_index is None:
            raise RuntimeError("compact gap generation has no active track index")

        track_heightfield = (
            heightfield_template + heightfield_noise
            if heightfield_noise is not None
            else heightfield_template.copy()
        )
        wall_px = int(wall_thickness / self.cfg.horizontal_scale) + 1
        corridor = slice(max(0, wall_px - 1), min(-1, -wall_px + 1))
        cursor = self.sequence_initial_offset
        near_edges = []
        far_edges = []
        widths = []
        depths = []

        for gap_index in range(self.sequence_count):
            width_px, width = self._sample_gap_width(difficulty)
            depth = self._sample_gap_depth()
            start_px = int(round(cursor / self.cfg.horizontal_scale))
            end_px = start_px + width_px
            physical_near = start_px * self.cfg.horizontal_scale
            physical_far = end_px * self.cfg.horizontal_scale
            if start_px < 0 or end_px > self.track_block_resolution[0]:
                raise ValueError(
                    "compact gap {} [{:.3f}, {:.3f}] does not fit in {:.3f} m block"
                    .format(
                        gap_index + 1,
                        physical_near,
                        physical_far,
                        self.env_block_length,
                    )
                )
            track_heightfield[start_px:end_px, corridor] -= (
                depth / self.cfg.vertical_scale
            )
            near_edges.append(physical_near)
            far_edges.append(physical_far)
            widths.append(width)
            depths.append(depth)
            if gap_index + 1 < self.sequence_count:
                cursor = physical_far + self._sample_sequence_spacing()

        if far_edges[-1] + self.sequence_landing_length > self.env_block_length + 1e-6:
            raise ValueError("compact sequence has insufficient final landing length")

        row_idx, col_idx = self._active_track_index
        # Geometry is relative to the environment origin.  Block zero is the
        # approach and block one contains the complete compact sequence.
        block_origin = self.env_block_length
        self.compact_gap_near_map[row_idx, col_idx] = torch.tensor(
            near_edges, dtype=torch.float32, device=self.device
        ) + block_origin
        self.compact_gap_far_map[row_idx, col_idx] = torch.tensor(
            far_edges, dtype=torch.float32, device=self.device
        ) + block_origin
        self.compact_gap_width_map[row_idx, col_idx] = torch.tensor(
            widths, dtype=torch.float32, device=self.device
        )
        self.compact_gap_depth_map[row_idx, col_idx] = torch.tensor(
            depths, dtype=torch.float32, device=self.device
        )

        track_trimesh = convert_heightfield_to_trimesh(
            self.fill_heightfield_to_scale(track_heightfield),
            self.cfg.horizontal_scale,
            self.cfg.vertical_scale,
            self.cfg.slope_treshold,
        )
        block_info = torch.tensor(
            [far_edges[-1], max(depths)],
            dtype=torch.float32,
            device=self.device,
        )
        return track_trimesh, track_heightfield, block_info, 0

    def get_compact_gap_geometry(self, rows, cols):
        """Return per-environment near/far/width/depth tensors."""
        return (
            self.compact_gap_near_map[rows, cols],
            self.compact_gap_far_map[rows, cols],
            self.compact_gap_width_map[rows, cols],
            self.compact_gap_depth_map[rows, cols],
        )

    def get_penetration_depths(self, sample_points, mask_only=False):
        """Use the physical multi-gap heightfield instead of one-gap metadata."""
        terrain_heights = self.get_terrain_heights(sample_points)
        depths = torch.clamp(terrain_heights - sample_points[..., 2], min=0.0)
        depths[~torch.isfinite(depths)] = 0.0
        return (depths > 0.0).to(depths.dtype) if mask_only else depths
