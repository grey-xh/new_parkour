"""Deployable temporal observer for the second course Gap.

The spatial depth encoder is kept outside this module so a trained, frozen
single-frame observer can be reused.  This module consumes its feature history
and the matching proprioceptive history, then predicts Gap2 in the *current*
yaw-aligned robot frame.  Simulator geometry and visibility are training
labels only and are never inputs to this module.
"""

import torch
import torch.nn.functional as F
from torch import nn


class TemporalGapGeometryObserver(nn.Module):
    """Fuse depth-feature and proprioceptive histories into current Gap2.

    The output is ``(geometry, confidence, raw)`` where geometry follows the
    repository's seven-value Gap convention.  Only longitudinal geometry and
    depth are predicted because the compact course is straight; the remaining
    values stay at their deployable zero defaults.
    """

    def __init__(
        self,
        depth_feature_size,
        proprio_size,
        proprio_feature_size=64,
        hidden_size=128,
        num_gap_slots=1,
        min_width=0.20,
        max_width=0.90,
        longitudinal_offset=0.0,
    ):
        super().__init__()
        self.depth_feature_size = int(depth_feature_size)
        self.proprio_size = int(proprio_size)
        self.proprio_feature_size = int(proprio_feature_size)
        self.hidden_size = int(hidden_size)
        self.num_gap_slots = int(num_gap_slots)
        self.min_width = float(min_width)
        self.max_width = float(max_width)
        self.longitudinal_offset = float(longitudinal_offset)
        if self.depth_feature_size <= 0 or self.proprio_size <= 0:
            raise ValueError("temporal observer input sizes must be positive")
        if not 0.0 < self.min_width < self.max_width:
            raise ValueError("temporal observer width bounds are invalid")
        if self.num_gap_slots < 1:
            raise ValueError("num_gap_slots must be positive")

        self.proprio_encoder = nn.Sequential(
            nn.Linear(self.proprio_size, self.proprio_feature_size),
            nn.ELU(),
            nn.Linear(self.proprio_feature_size, self.proprio_feature_size),
            nn.ELU(),
        )
        self.temporal_encoder = nn.GRU(
            self.depth_feature_size + self.proprio_feature_size + 1,
            self.hidden_size,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ELU(),
            # Per physical course slot: presence, near_x, near_y,
            # far_x, far_y, depth.
            nn.Linear(self.hidden_size, self.num_gap_slots * 6),
        )
        # Course-specific correction heads isolate late P2 calibration from
        # the shared temporal representation.  They are zero initialized, so
        # legacy checkpoints retain bitwise-identical observer outputs until
        # this module is explicitly selected for training.
        self.course_residual_heads = nn.ModuleList([
            nn.Linear(self.hidden_size, 6)
            for _ in range(self.num_gap_slots)
        ])
        with torch.no_grad():
            # Conservative cold start: no write until the observer is trained.
            self.head[-1].bias.zero_()
            initial = self.head[-1].bias.reshape(self.num_gap_slots, 6)
            initial[:, 0] = -4.0
            initial[:, 1] = 1.0 + torch.arange(
                self.num_gap_slots, dtype=initial.dtype
            )
            initial[:, 3] = initial[:, 1] + 0.4
            for residual_head in self.course_residual_heads:
                residual_head.weight.zero_()
                residual_head.bias.zero_()

    def forward(self, depth_features, proprio_history, valid_history=None):
        """Predict from oldest-to-newest histories shaped ``[B, H, ...]``."""
        if depth_features.ndim != 3 or proprio_history.ndim != 3:
            raise ValueError("temporal observer histories must be [B, H, F]")
        if depth_features.shape[:2] != proprio_history.shape[:2]:
            raise ValueError("depth and proprio histories must be aligned")
        if depth_features.shape[-1] != self.depth_feature_size:
            raise ValueError("unexpected temporal depth feature size")
        if proprio_history.shape[-1] != self.proprio_size:
            raise ValueError("unexpected temporal proprioceptive feature size")
        if valid_history is None:
            valid_history = torch.ones_like(depth_features[..., :1])
        if valid_history.shape != depth_features.shape[:2] + (1,):
            raise ValueError("valid_history must be [B, H, 1]")

        proprio_features = self.proprio_encoder(proprio_history)
        sequence = torch.cat(
            (depth_features, proprio_features, valid_history), dim=-1
        )
        encoded, _ = self.temporal_encoder(sequence)
        final_encoding = encoded[:, -1]
        raw = self.head(final_encoding).reshape(
            encoded.shape[0], self.num_gap_slots, 6
        )
        residual = torch.stack([
            residual_head(final_encoding)
            for residual_head in self.course_residual_heads
        ], dim=-2)
        raw = raw + residual
        confidence = torch.sigmoid(raw[..., 0])
        # A scalar range calibration learned from the training split shifts
        # both edges together. It preserves predicted width, slot order, and
        # variable inter-Gap spacing; unlike a layout prior it cannot create a
        # missing Gap or supply downstream geometry.
        raw_near_x = raw[..., 1]
        near_x = raw_near_x + self.longitudinal_offset
        near_y = raw[..., 2]
        raw_delta_x = raw[..., 3] - raw_near_x
        raw_delta_y = raw[..., 4] - near_y
        raw_width = torch.sqrt(
            raw_delta_x.square() + raw_delta_y.square() + 1.0e-8
        )
        width = raw_width.clamp(self.min_width, self.max_width)
        far_x = near_x + width * raw_delta_x / raw_width
        far_y = near_y + width * raw_delta_y / raw_width
        depth = F.softplus(raw[..., 5])
        heading = torch.atan2(far_y - near_y, far_x - near_x)
        geometry = raw.new_zeros(raw.shape[0], self.num_gap_slots, 7)
        geometry[..., 0] = near_x
        geometry[..., 1] = near_y
        geometry[..., 2] = far_x
        geometry[..., 3] = far_y
        geometry[..., 4] = width
        geometry[..., 5] = depth
        geometry[..., 6] = heading
        if self.num_gap_slots == 1:
            geometry = geometry.squeeze(-2)
            confidence = confidence.squeeze(-1)
            raw = raw.squeeze(-2)
        return geometry, confidence, raw
