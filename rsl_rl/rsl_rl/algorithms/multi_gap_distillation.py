"""Distillation losses for :class:`MultiGapStudentPolicy`."""

import math

import torch
import torch.nn.functional as F

from rsl_rl.algorithms.estimator import EstimatorTPPO
from rsl_rl.storage.rollout_storage import AuxiliaryActionLabelRollout
from rsl_rl.utils import unpad_trajectories
from rsl_rl.utils.collections import namedarraytuple


class MultiGapDistillationTPPO(EstimatorTPPO):
    """TPPO plus temporal ego-motion, gap-memory and reliability losses."""

    def __init__(
        self,
        *args,
        ego_motion_loss_coef=1.0,
        motion_uncertainty_loss_coef=0.1,
        contact_state_loss_coef=0.5,
        base_height_loss_coef=0.5,
        gap_visual_loss_coef=2.0,
        gap_memory_loss_coef=1.0,
        gap_fused_loss_coef=2.0,
        gap_takeoff_loss_coef=0.0,
        gap_takeoff_tail_loss_coef=0.0,
        gap_takeoff_event_tail_loss_coef=0.0,
        gap_takeoff_tail_fraction=0.2,
        gap_takeoff_gap1_weight=1.0,
        gap_course_order_loss_coef=0.0,
        gap_course_order_margin=0.25,
        temporal_gap_loss_coef=2.0,
        gap_visibility_loss_coef=0.5,
        reliability_gate_loss_coef=0.5,
        depth_quality_loss_coef=0.25,
        depth_frame_loss_coef=0.1,
        terrain_latent_loss_coef=0.0,
        terrain_teacher_forcing_prob=0.0,
        terrain_teacher_component="height_measurements",
        gate_target_temperature=0.1,
        memory_supervision_confidence_threshold=0.05,
        control_dt=0.02,
        teacher_height_scan_min_x=-0.5,
        teacher_height_scan_max_x=1.5,
        visual_gap_label_min_x=0.15,
        visual_gap_label_max_x=2.5,
        takeoff_gap_near_min=-0.05,
        takeoff_gap_near_max=0.45,
        visual_height_loss_coef=0.0,
        visual_height_positive_weight=5.0,
        critical_action_loss_weight=1.0,
        critical_gap_near_min=-0.5,
        critical_gap_near_max=1.5,
        gap1_action_delta_loss_coef=0.0,
        gap1_action_delta_beta=0.02,
        gap1_action_delta_offphase_only=False,
        gap1_teacher_action_loss_coef=0.0,
        dynamics_belief_loss_coef=0.0,
        dynamics_belief_loss_beta=0.05,
        dynamics_belief_warmup_steps=10,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        required_method = "get_auxiliary_predictions"
        if not hasattr(self.actor_critic, required_method):
            raise TypeError(
                "MultiGapDistillationTPPO requires MultiGapStudentPolicy"
            )
        self.ego_motion_loss_coef = ego_motion_loss_coef
        self.motion_uncertainty_loss_coef = motion_uncertainty_loss_coef
        self.contact_state_loss_coef = contact_state_loss_coef
        self.base_height_loss_coef = base_height_loss_coef
        self.gap_visual_loss_coef = gap_visual_loss_coef
        self.gap_memory_loss_coef = gap_memory_loss_coef
        self.gap_fused_loss_coef = gap_fused_loss_coef
        self.gap_takeoff_loss_coef = gap_takeoff_loss_coef
        self.gap_takeoff_tail_loss_coef = float(
            gap_takeoff_tail_loss_coef
        )
        self.gap_takeoff_event_tail_loss_coef = float(
            gap_takeoff_event_tail_loss_coef
        )
        self.gap_takeoff_tail_fraction = float(
            gap_takeoff_tail_fraction
        )
        self.gap_takeoff_gap1_weight = float(gap_takeoff_gap1_weight)
        self.gap_course_order_loss_coef = float(
            gap_course_order_loss_coef
        )
        self.gap_course_order_margin = float(gap_course_order_margin)
        self.temporal_gap_loss_coef = temporal_gap_loss_coef
        self.gap_visibility_loss_coef = gap_visibility_loss_coef
        self.reliability_gate_loss_coef = reliability_gate_loss_coef
        self.depth_quality_loss_coef = depth_quality_loss_coef
        self.depth_frame_loss_coef = depth_frame_loss_coef
        self.terrain_latent_loss_coef = float(terrain_latent_loss_coef)
        self.terrain_teacher_forcing_prob = float(
            terrain_teacher_forcing_prob
        )
        self.terrain_teacher_component = terrain_teacher_component
        self.gate_target_temperature = float(gate_target_temperature)
        self.memory_supervision_confidence_threshold = float(
            memory_supervision_confidence_threshold
        )
        self.control_dt = float(control_dt)
        self.teacher_height_scan_min_x = float(teacher_height_scan_min_x)
        self.teacher_height_scan_max_x = float(teacher_height_scan_max_x)
        self.visual_gap_label_min_x = float(visual_gap_label_min_x)
        self.visual_gap_label_max_x = float(visual_gap_label_max_x)
        if self.visual_gap_label_max_x <= self.visual_gap_label_min_x:
            raise ValueError(
                "visual_gap_label_max_x must exceed visual_gap_label_min_x"
            )
        self.takeoff_gap_near_min = float(takeoff_gap_near_min)
        self.takeoff_gap_near_max = float(takeoff_gap_near_max)
        if self.takeoff_gap_near_max <= self.takeoff_gap_near_min:
            raise ValueError(
                "takeoff_gap_near_max must exceed takeoff_gap_near_min"
            )
        if self.gap_takeoff_tail_loss_coef < 0.0:
            raise ValueError(
                "gap_takeoff_tail_loss_coef must be non-negative"
            )
        if self.gap_takeoff_event_tail_loss_coef < 0.0:
            raise ValueError(
                "gap_takeoff_event_tail_loss_coef must be non-negative"
            )
        if not 0.0 < self.gap_takeoff_tail_fraction <= 1.0:
            raise ValueError(
                "gap_takeoff_tail_fraction must be in (0, 1]"
            )
        if self.gap_takeoff_gap1_weight <= 0.0:
            raise ValueError(
                "gap_takeoff_gap1_weight must be positive"
            )
        if self.gap_course_order_loss_coef < 0.0:
            raise ValueError(
                "gap_course_order_loss_coef must be non-negative"
            )
        if self.gap_course_order_margin < 0.0:
            raise ValueError(
                "gap_course_order_margin must be non-negative"
            )
        self.visual_height_loss_coef = float(visual_height_loss_coef)
        self.visual_height_positive_weight = float(
            visual_height_positive_weight
        )
        self.critical_action_loss_weight = float(
            critical_action_loss_weight
        )
        self.critical_gap_near_min = float(critical_gap_near_min)
        self.critical_gap_near_max = float(critical_gap_near_max)
        self.gap1_action_delta_loss_coef = float(
            gap1_action_delta_loss_coef
        )
        self.gap1_action_delta_beta = float(gap1_action_delta_beta)
        self.gap1_action_delta_offphase_only = bool(
            gap1_action_delta_offphase_only
        )
        self.gap1_teacher_action_loss_coef = float(
            gap1_teacher_action_loss_coef
        )
        self.dynamics_belief_loss_coef = float(
            dynamics_belief_loss_coef
        )
        self.dynamics_belief_loss_beta = float(
            dynamics_belief_loss_beta
        )
        self.dynamics_belief_warmup_steps = int(
            dynamics_belief_warmup_steps
        )
        if self.gap1_action_delta_loss_coef < 0.0:
            raise ValueError(
                "gap1_action_delta_loss_coef must be non-negative"
            )
        if self.gap1_action_delta_beta <= 0.0:
            raise ValueError("gap1_action_delta_beta must be positive")
        if self.gap1_teacher_action_loss_coef < 0.0:
            raise ValueError(
                "gap1_teacher_action_loss_coef must be non-negative"
            )
        if self.dynamics_belief_loss_coef < 0.0:
            raise ValueError(
                "dynamics_belief_loss_coef must be non-negative"
            )
        if self.dynamics_belief_loss_beta <= 0.0:
            raise ValueError("dynamics_belief_loss_beta must be positive")
        if self.dynamics_belief_warmup_steps < 0:
            raise ValueError(
                "dynamics_belief_warmup_steps must be non-negative"
            )
        self.transition = AuxiliaryActionLabelRollout.Transition()

    def _critical_action_phase(self, target):
        gap_near = target["gap_geometry_gt"][..., 0]
        gap_far = target["gap_geometry_gt"][..., 2]
        active_gap = (
            target["gap_valid_gt"].bool()
            & target["gap_future_gt"].bool()
            & (gap_near <= self.critical_gap_near_max)
            & (gap_far >= self.critical_gap_near_min)
        ).any(dim=-1)
        insufficient_contact = (
            target["contact_state_gt"].bool().sum(dim=-1) < 2
        )
        return active_gap | insufficient_contact

    def init_storage(self, *args, **kwargs):
        self.storage = AuxiliaryActionLabelRollout(
            *args,
            **kwargs,
            buffer_dilation_ratio=self.buffer_dilation_ratio,
            device=self.device,
        )

    def collect_transition_from_dataset(self, transition, infos):
        if transition.auxiliary is None:
            raise ValueError(
                "The selected dataset has no multi-gap auxiliary supervision"
            )
        self.transition.auxiliary = transition.auxiliary
        return super().collect_transition_from_dataset(transition, infos)

    def set_online_auxiliary(self, auxiliary):
        """Attach simulator supervision to the current DAgger transition."""
        if auxiliary is None:
            raise ValueError("Online multi-gap DAgger needs auxiliary labels")
        field_names = tuple(auxiliary.keys())
        if not hasattr(self, "_online_auxiliary_type"):
            self._online_auxiliary_type = namedarraytuple(
                "OnlineMultiGapAuxiliary", field_names
            )
            self._online_auxiliary_fields = field_names
        elif field_names != self._online_auxiliary_fields:
            raise ValueError("Online auxiliary fields changed during rollout")
        self.transition.auxiliary = self._online_auxiliary_type(
            *(auxiliary[name] for name in field_names)
        )

    @staticmethod
    def _valid_mean(values, valid):
        valid = valid.bool()
        if valid.any():
            return values[valid].mean()
        return values.sum() * 0.0

    @staticmethod
    def _grouped_tail_mean(
        values, valid, course_index, num_course_gaps, tail_fraction,
        gap1_weight=1.0,
    ):
        """Average each physical Gap/edge tail without majority domination."""
        valid = valid.bool()
        course_index = course_index.long()
        tail_losses = []
        tail_weights = []
        for gap in range(num_course_gaps):
            gap_valid = valid & (course_index == gap)
            for edge in range(values.shape[-1]):
                selected = values[..., edge][gap_valid]
                if selected.numel() == 0:
                    continue
                tail_count = max(
                    1, int(math.ceil(selected.numel() * tail_fraction))
                )
                tail_losses.append(
                    torch.topk(
                        selected, tail_count, sorted=False
                    ).values.mean()
                )
                tail_weights.append(gap1_weight if gap == 0 else 1.0)
        if tail_losses:
            stacked = torch.stack(tail_losses)
            weights = stacked.new_tensor(tail_weights)
            return (stacked * weights).sum() / weights.sum()
        return values.sum() * 0.0

    @staticmethod
    def _airborne_rising_mask(airborne, masks):
        """Find valid ground-to-air transitions without crossing padding."""
        if airborne.shape[-1:] == (1,):
            airborne = airborne.squeeze(-1)
        airborne = airborne.bool()
        if masks is None:
            raise RuntimeError(
                "Takeoff-event supervision requires recurrent masks"
            )
        masks = masks.bool()
        if airborne.shape != masks.shape:
            raise RuntimeError(
                "Airborne labels do not match recurrent masks: {} != {}"
                .format(tuple(airborne.shape), tuple(masks.shape))
            )
        rising = torch.zeros_like(airborne)
        rising[1:] = (
            airborne[1:]
            & ~airborne[:-1]
            & masks[1:]
            & masks[:-1]
        )
        return rising

    @staticmethod
    def _course_order_hinge(
        geometry, valid, course_index, platform_margin
    ):
        """Penalize a later physical Gap entering an earlier Gap's platform."""
        valid = valid.bool()
        course_index = course_index.long()
        pair_losses = []
        slot_count = geometry.shape[-2]
        for first_slot in range(slot_count):
            for second_slot in range(first_slot + 1, slot_count):
                first_id = course_index[..., first_slot]
                second_id = course_index[..., second_slot]
                known_pair = (
                    valid[..., first_slot]
                    & valid[..., second_slot]
                    & (first_id >= 0)
                    & (second_id >= 0)
                    & (first_id != second_id)
                )
                first_is_earlier = first_id < second_id
                earlier_far = torch.where(
                    first_is_earlier,
                    geometry[..., first_slot, 2],
                    geometry[..., second_slot, 2],
                )
                later_near = torch.where(
                    first_is_earlier,
                    geometry[..., second_slot, 0],
                    geometry[..., first_slot, 0],
                )
                violation = torch.relu(
                    earlier_far + platform_margin - later_near
                ).square()
                if known_pair.any():
                    pair_losses.append(violation[known_pair].mean())
        if pair_losses:
            return torch.stack(pair_losses).mean()
        return geometry.sum() * 0.0

    @staticmethod
    def _course_targets_for_slots(geometry, valid, future, visible, course_index):
        """Align immutable course labels with shifted tracker slots.

        Retirement moves Gap2 to local slot zero. Absent/pending slots have
        no physical identity and must not be supervised as a different Gap.
        """
        course_index = course_index.long()
        known = (course_index >= 0) & (course_index < geometry.shape[-2])
        index = course_index.clamp(0, geometry.shape[-2] - 1)
        aligned_geometry = torch.gather(
            geometry, -2,
            index.unsqueeze(-1).expand(*index.shape, geometry.shape[-1]),
        )
        aligned_geometry = torch.where(
            known.unsqueeze(-1), aligned_geometry,
            torch.zeros_like(aligned_geometry),
        )
        aligned_masks = tuple(
            torch.gather(mask.bool(), -1, index) & known
            for mask in (valid, future, visible)
        )
        return (aligned_geometry,) + aligned_masks

    @staticmethod
    def _balanced_binary_mean(values, targets, valid):
        """Average positive and negative examples independently per slot."""
        slot_losses = []
        for slot in range(values.shape[-1]):
            slot_valid = valid[..., slot].bool()
            slot_target = targets[..., slot].bool()
            class_losses = []
            positive = slot_valid & slot_target
            negative = slot_valid & ~slot_target
            if positive.any():
                class_losses.append(values[..., slot][positive].mean())
            if negative.any():
                class_losses.append(values[..., slot][negative].mean())
            if class_losses:
                slot_losses.append(torch.stack(class_losses).mean())
        if slot_losses:
            return torch.stack(slot_losses).mean()
        return values.sum() * 0.0

    @staticmethod
    def _select_valid_steps(value, masks):
        if masks is None:
            return value
        return value[masks]

    def _gap1_oracle_phase_weight(self, targets, masks):
        """Training-only physical Gap1 window in recurrent action order."""
        gap1_geometry = targets.gap_geometry_gt[..., 0, :]
        gap1_valid = targets.gap_valid_gt[..., 0].bool()
        gap1_weight = self.actor_critic.gap1_phase_window_gate(
            gap1_geometry[..., 0],
            gap1_geometry[..., 2],
            self.actor_critic.gap1_phase_near_x_start,
            self.actor_critic.gap1_phase_far_x_end,
            self.actor_critic.gap1_phase_gate_temperature,
        )
        gap1_weight = (
            gap1_weight * gap1_valid.to(gap1_weight.dtype)
        ).detach()
        if masks is not None:
            # Preserve the original per-environment recurrent order used by
            # action labels. Direct boolean indexing flattens padded
            # trajectories in a different order after episode boundaries.
            gap1_weight = unpad_trajectories(
                gap1_weight.unsqueeze(-1), masks
            ).squeeze(-1)
        return gap1_weight

    @staticmethod
    def _compact_gaps_by_distance(geometry, active):
        """Move currently observable Gaps to local distance-ordered slots."""
        sort_key = torch.where(
            active,
            geometry[..., 0],
            torch.full_like(geometry[..., 0], torch.inf),
        )
        indices = torch.argsort(sort_key, dim=-1)
        compact_geometry = torch.gather(
            geometry,
            -2,
            indices.unsqueeze(-1).expand(*indices.shape, geometry.shape[-1]),
        )
        compact_active = torch.gather(active, -1, indices)
        return compact_geometry, compact_active

    def _camera_capture_targets(self, targets):
        """Align visual labels with the delayed frame's capture timestep."""
        geometry = targets.gap_geometry_gt
        valid = targets.gap_valid_gt.bool()
        future = targets.gap_future_gt.bool()
        if geometry.ndim < 4:
            active = (
                valid & future
                & (geometry[..., 0] >= self.visual_gap_label_min_x)
                & (geometry[..., 0] <= self.visual_gap_label_max_x)
                & (geometry[..., 2] > geometry[..., 0])
            )
            label_available = torch.ones_like(active[..., :1])
            return geometry, active, label_available
        sequence_length, batch_size = geometry.shape[:2]
        age_steps = torch.round(
            targets.depth_frame_age[..., 0] / self.control_dt
        ).long()
        time = torch.arange(
            sequence_length, device=geometry.device
        ).unsqueeze(1).expand(sequence_length, batch_size)
        capture_time = (time - age_steps).clamp(0, sequence_length - 1)
        # The image can predate the current recurrent/storage sequence.  Its
        # pixels remain usable by the policy, but the matching simulator
        # geometry is absent from this minibatch, so do not invent a target by
        # clamping to sequence step zero.  The episode check also rejects an
        # image whose nominal capture time lies before a reset.
        label_available = time >= age_steps
        if hasattr(targets, "episode_step"):
            label_available &= targets.episode_step[..., 0] >= age_steps
        geometry_index = capture_time[..., None, None].expand(
            sequence_length,
            batch_size,
            geometry.shape[-2],
            geometry.shape[-1],
        )
        active_index = capture_time[..., None].expand(
            sequence_length, batch_size, valid.shape[-1]
        )
        capture_geometry = torch.gather(geometry, 0, geometry_index)
        capture_valid = torch.gather(valid, 0, active_index)
        capture_future = torch.gather(future, 0, active_index)
        # Visual supervision and terrain-memory supervision have deliberately
        # different support.  Once a Gap near edge is behind the camera, its
        # complete interval cannot be reconstructed from the current pixels;
        # historical memory must carry it instead.  Likewise, far intervals
        # occupy too few rows in the cropped 48x64 depth image.  Training the
        # visual head on either case creates impossible labels and duplicates
        # the passed Gap as a downstream candidate.
        capture_active = (
            capture_valid & capture_future
            & (capture_geometry[..., 0] >= self.visual_gap_label_min_x)
            & (capture_geometry[..., 0] <= self.visual_gap_label_max_x)
            & (capture_geometry[..., 2] > capture_geometry[..., 0])
        )
        return capture_geometry, capture_active, label_available.unsqueeze(-1)

    def compute_losses(self, minibatch):
        if self.terrain_teacher_forcing_prob > 0.0:
            self.actor_critic.set_terrain_teacher_forcing(
                minibatch.auxiliary,
                self.terrain_teacher_forcing_prob,
            )
        try:
            losses, inter_vars, stats = super().compute_losses(minibatch)
        finally:
            self.actor_critic.clear_terrain_teacher_forcing()
        predictions = self.actor_critic.get_auxiliary_predictions()
        targets = minibatch.auxiliary
        masks = minibatch.masks
        (
            capture_geometry,
            capture_visible,
            capture_label_available,
        ) = self._camera_capture_targets(targets)

        pred = {
            name: self._select_valid_steps(value, masks)
            for name, value in predictions.items()
        }
        target = {
            name: self._select_valid_steps(value, masks)
            for name, value in targets.items()
        }

        # A smaller-slot curriculum may reuse the successful prefix of a
        # longer-course dataset.  Keep the first N immutable physical course
        # identities and never let later Gaps leak into a two-slot target.
        prediction_gap_slots = pred["fused_gap"].shape[-2]
        dataset_gap_slots = target["gap_geometry_gt"].shape[-2]
        if prediction_gap_slots > dataset_gap_slots:
            raise RuntimeError(
                "Policy predicts {} Gap slots but dataset contains only {}"
                .format(prediction_gap_slots, dataset_gap_slots)
            )
        if prediction_gap_slots < dataset_gap_slots:
            target["gap_geometry_gt"] = target["gap_geometry_gt"][
                ..., :prediction_gap_slots, :
            ]
            for name in ("gap_valid_gt", "gap_visible_gt", "gap_future_gt"):
                target[name] = target[name][..., :prediction_gap_slots]
            capture_geometry = capture_geometry[..., :prediction_gap_slots, :]
            capture_visible = capture_visible[..., :prediction_gap_slots]

        # Uniform behavior cloning is dominated by easy flat approach steps.
        # The closed-loop failures occur while a future Gap overlaps the
        # teacher scan or while the robot is airborne/landing, where a small
        # action phase error is catastrophic.  Reweight only the existing
        # teacher labels; this does not introduce oracle actor inputs.
        critical_phase = None
        if self.critical_action_loss_weight > 1.0:
            critical_phase = self._critical_action_phase(target)
        if self.critical_action_loss_weight > 1.0:
            action_error = torch.norm(
                self.actor_critic.action_mean - minibatch.action_labels,
                dim=-1,
            ).reshape(-1)
            critical_phase = critical_phase.reshape(-1)
            if action_error.numel() != critical_phase.numel():
                raise RuntimeError(
                    "Critical action labels do not match recurrent action "
                    "steps: {} != {}".format(
                        critical_phase.numel(), action_error.numel()
                    )
                )
            action_weight = torch.where(
                critical_phase,
                torch.full_like(
                    action_error, self.critical_action_loss_weight
                ),
                torch.ones_like(action_error),
            )
            losses["distillation_loss"] = (
                action_error * action_weight
            ).sum() / action_weight.sum().clamp_min(1.0)
            stats["critical_action_fraction"] = (
                critical_phase.float().mean().detach()
            )

        if self.terrain_latent_loss_coef > 0.0:
            with torch.no_grad():
                teacher_terrain_latent = (
                    self.teacher_actor_critic.get_encoder_latent(
                        minibatch.critic_obs,
                        self.terrain_teacher_component,
                    )
                )
            teacher_terrain_latent = self._select_valid_steps(
                teacher_terrain_latent, masks
            )
            terrain_latent_error = F.smooth_l1_loss(
                pred["terrain_latent"],
                teacher_terrain_latent,
                reduction="none",
            ).mean(dim=-1)
            losses["terrain_latent_loss"] = terrain_latent_error.mean()
            stats["terrain_latent_mae"] = torch.abs(
                pred["terrain_latent"] - teacher_terrain_latent
            ).mean().detach()

        if self.dynamics_belief_loss_coef > 0.0:
            if "dynamics_belief" not in pred:
                raise RuntimeError(
                    "dynamics belief supervision requires an enabled "
                    "policy dynamics_belief_head"
                )
            if "dynamics_config_gt" not in target:
                raise RuntimeError(
                    "dynamics belief supervision requires "
                    "dynamics_config_gt in the rollout"
                )
            dynamics_prediction = pred["dynamics_belief"]
            dynamics_target = target["dynamics_config_gt"].float()
            if dynamics_prediction.shape != dynamics_target.shape:
                raise RuntimeError(
                    "Dynamics belief/target shapes differ: {} != {}"
                    .format(
                        tuple(dynamics_prediction.shape),
                        tuple(dynamics_target.shape),
                    )
                )
            identifiable = (
                target["episode_step"].squeeze(-1)
                >= self.dynamics_belief_warmup_steps
            )
            dynamics_error = F.smooth_l1_loss(
                dynamics_prediction,
                dynamics_target,
                reduction="none",
                beta=self.dynamics_belief_loss_beta,
            ).mean(dim=-1)
            losses["dynamics_belief_loss"] = self._valid_mean(
                dynamics_error, identifiable
            )
            absolute_error = torch.abs(
                dynamics_prediction - dynamics_target
            )
            stats["dynamics_belief_mae"] = self._valid_mean(
                absolute_error.mean(dim=-1), identifiable
            ).detach()
            stats["dynamics_com_mae"] = self._valid_mean(
                absolute_error[..., 1:4].mean(dim=-1), identifiable
            ).detach()
            stats["dynamics_mass_mae"] = self._valid_mean(
                absolute_error[..., 4], identifiable
            ).detach()
            if absolute_error.shape[-1] > 5:
                stats["dynamics_motor_mae"] = self._valid_mean(
                    absolute_error[..., 5:].mean(dim=-1), identifiable
                ).detach()

        if self.visual_height_loss_coef > 0.0:
            height_slice = self.teacher_actor_critic.encoder_obs_slices[0][0]
            height_maps = minibatch.critic_obs[..., height_slice]
            sequence_length, batch_size = height_maps.shape[:2]
            age_steps = torch.round(
                targets.depth_frame_age[..., 0] / self.control_dt
            ).long()
            time = torch.arange(
                sequence_length, device=height_maps.device
            ).unsqueeze(1).expand(sequence_length, batch_size)
            capture_time = (time - age_steps).clamp(0, sequence_length - 1)
            height_index = capture_time[..., None].expand_as(height_maps)
            capture_height_maps = torch.gather(
                height_maps, 0, height_index
            )
            base_height_maps = targets.base_height_gt[..., 0]
            capture_base_height = torch.gather(
                base_height_maps, 0, capture_time
            )
            capture_baseline = (
                capture_base_height + self.actor_critic.height_measurements_offset
            ).clamp(-1.0, 1.0) * self.actor_critic.height_measurements_scale
            capture_height_residual = (
                capture_height_maps - capture_baseline.unsqueeze(-1)
            ).clamp_min(0.0)
            capture_height_maps = self._select_valid_steps(
                capture_height_maps, masks
            )
            capture_height_residual = self._select_valid_steps(
                capture_height_residual, masks
            )
            new_frame = target["depth_is_new"].bool().squeeze(-1)
            if (
                self.actor_critic.use_visual_height_profile_bridge
                or self.actor_critic.use_spatial_visual_height_profile_bridge
            ):
                capture_gap = self._select_valid_steps(capture_geometry, masks)
                capture_active = self._select_valid_steps(
                    capture_visible, masks
                )
                # A single monocular frame can reliably supervise the first
                # visible discontinuity.  Labelling every geometrically
                # in-FOV Gap asks the network to infer a farther Gap through
                # the nearer platform/edge and creates contradictory targets.
                # Later Gaps become the nearest object after the previous one
                # is passed; temporal memory is responsible for continuity.
                nearest_key = torch.where(
                    capture_active,
                    capture_gap[..., 0],
                    torch.full_like(capture_gap[..., 0], torch.inf),
                )
                nearest_slot = nearest_key.argmin(dim=-1)
                has_visible_gap = capture_active.any(dim=-1)
                nearest_active = F.one_hot(
                    nearest_slot, num_classes=capture_gap.shape[-2]
                ).bool()
                capture_active = (
                    capture_active
                    & nearest_active
                    & has_visible_gap.unsqueeze(-1)
                )
                grid_x = self.actor_critic.height_measurement_grid.reshape(
                    21, 11, 2
                )[:, 0, 0]
                lower = torch.minimum(
                    capture_gap[..., 0], capture_gap[..., 2]
                ).unsqueeze(-1)
                upper = torch.maximum(
                    capture_gap[..., 0], capture_gap[..., 2]
                ).unsqueeze(-1)
                inside = (
                    capture_active.unsqueeze(-1)
                    & (grid_x >= lower)
                    & (grid_x <= upper)
                )
                positive = inside.any(dim=-2)
                target_depth = (
                    inside.to(capture_gap.dtype)
                    * capture_gap[..., 5].unsqueeze(-1)
                    * self.actor_critic.height_measurements_scale
                ).amax(dim=-2)
                confidence_logits = pred[
                    "visual_height_confidence_logits"
                ].reshape(-1, 21, 11).mean(dim=-1)
                predicted_depth = pred["visual_height_depth"].reshape(
                    -1, 21, 11
                ).mean(dim=-1)
                predicted_confidence = pred[
                    "visual_height_confidence"
                ].reshape(-1, 21, 11).mean(dim=-1)
            else:
                positive = capture_height_residual > 0.25
                target_depth = capture_height_residual
                confidence_logits = pred[
                    "visual_height_confidence_logits"
                ]
                predicted_depth = pred["visual_height_depth"]
                predicted_confidence = pred["visual_height_confidence"]
            classification_error = F.binary_cross_entropy_with_logits(
                confidence_logits,
                positive.to(confidence_logits.dtype),
                reduction="none",
            )
            positive_float = positive.to(classification_error.dtype)
            negative_float = (~positive).to(classification_error.dtype)
            positive_classification = (
                classification_error * positive_float
            ).sum(dim=-1) / positive_float.sum(dim=-1).clamp_min(1)
            negative_classification = (
                classification_error * negative_float
            ).sum(dim=-1) / negative_float.sum(dim=-1).clamp_min(1)
            has_positive = positive.any(dim=-1)
            classification_error = negative_classification + torch.where(
                has_positive,
                positive_classification,
                torch.zeros_like(positive_classification),
            )
            depth_error = F.smooth_l1_loss(
                predicted_depth,
                target_depth,
                reduction="none",
            )
            depth_error = (
                depth_error * positive.to(depth_error.dtype)
            ).sum(dim=-1) / positive.sum(dim=-1).clamp_min(1)
            visual_height_error = classification_error + depth_error
            losses["visual_height_loss"] = self._valid_mean(
                visual_height_error, new_frame
            )
            stats["visual_height_mae"] = self._valid_mean(
                torch.abs(
                    pred["visual_height_measurements"] - capture_height_maps
                ).mean(dim=-1),
                new_frame,
            ).detach()
            predicted_positive = predicted_confidence[new_frame] > 0.5
            positive_for_stats = positive[new_frame]
            true_positive = predicted_positive & positive_for_stats
            stats["visual_height_precision"] = (
                true_positive.sum().float()
                / predicted_positive.sum().clamp_min(1)
            ).detach()
            stats["visual_height_recall"] = (
                true_positive.sum().float()
                / positive_for_stats.sum().clamp_min(1)
            ).detach()

        supervised_ego_motion = pred.get(
            "learned_ego_motion", pred["ego_motion"]
        )
        # Forward translation is the quantity integrated into every stored
        # near/far edge.  A 5 cm per-step bias looked tiny after the previous
        # six-axis Smooth-L1 average, yet accumulated into metre-scale Gap
        # drift. Use a near-L1 objective and explicitly prioritize dx.
        ego_axis_weights = supervised_ego_motion.new_tensor(
            [12.0, 2.0, 2.0, 1.0, 1.0, 2.0]
        )
        ego_error = F.smooth_l1_loss(
            supervised_ego_motion,
            target["ego_motion_gt"],
            reduction="none",
            beta=0.005,
        )
        ego_error = (
            ego_error * ego_axis_weights
        ).sum(dim=-1) / ego_axis_weights.sum()
        losses["ego_motion_loss"] = self._valid_mean(
            ego_error, target["ego_motion_valid"].squeeze(-1)
        )
        motion_nll = 0.5 * (
            torch.exp(-pred["ego_motion_log_variance"])
            * (supervised_ego_motion - target["ego_motion_gt"]).square()
            + pred["ego_motion_log_variance"]
        ).mean(dim=-1)
        losses["motion_uncertainty_loss"] = self._valid_mean(
            motion_nll, target["ego_motion_valid"].squeeze(-1)
        )

        contact_loss = F.binary_cross_entropy(
            pred["contact_probability"],
            target["contact_state_gt"].float(),
            reduction="none",
        ).mean(dim=-1)
        losses["contact_state_loss"] = contact_loss.mean()
        height_loss = F.smooth_l1_loss(
            pred["base_height"], target["base_height_gt"].float(),
            reduction="none",
        ).squeeze(-1)
        losses["base_height_loss"] = height_loss.mean()

        gap_valid = target["gap_valid_gt"].bool()
        gap_visible = target["gap_visible_gt"].bool() & gap_valid
        gap_future = target["gap_future_gt"].bool() & gap_valid
        capture_label_available = self._select_valid_steps(
            capture_label_available, masks
        )
        visual_supervision_mask = (
            target["depth_is_new"].bool() & capture_label_available
        ).expand_as(gap_visible)
        # The visual head predicts geometry at image capture time. A single
        # delayed image cannot identify its randomly sampled latency; the
        # policy aligns this measurement to control time using a deployment-
        # available timestamp/latency estimate and short-horizon ego motion.
        visual_geometry_source = self._select_valid_steps(
            capture_geometry, masks
        )
        visual_active_source = (
            self._select_valid_steps(capture_visible, masks)
            & visual_supervision_mask
        )
        visual_target_gap, visual_target_active = (
            self._compact_gaps_by_distance(
                visual_geometry_source,
                visual_active_source,
            )
        )
        # near/far are the safety-critical longitudinal anchors. With beta=1,
        # a 30 cm range error contributed only 0.045 before the seven-field
        # average and produced a weak gradient. Preserve robustness near zero
        # while making errors above 5 cm effectively L1.
        gap_field_weights = pred["visual_gap"].new_tensor(
            [4.0, 0.5, 4.0, 0.5, 2.0, 1.0, 0.5]
        )
        visual_error = F.smooth_l1_loss(
            pred["visual_gap"], visual_target_gap,
            reduction="none", beta=0.05,
        )
        visual_error = (
            visual_error * gap_field_weights
        ).sum(dim=-1) / gap_field_weights.sum()
        # Successful trajectories contain many more close/over-gap frames
        # than initial approach frames.  Without balancing, the local visual
        # head minimizes average loss by mapping a clearly distant Gap to the
        # common ~1 m range, which makes the actor refuse to accelerate from
        # its reset pose.  Equalize coarse distance bands while retaining the
        # exact per-frame regression target.
        visual_distance = visual_target_gap[..., 0]
        visual_distance_weight = torch.where(
            visual_distance >= 1.5,
            torch.full_like(visual_distance, 5.0),
            torch.where(
                visual_distance >= 0.5,
                torch.full_like(visual_distance, 2.0),
                torch.ones_like(visual_distance),
            ),
        )
        visual_error = visual_error * visual_distance_weight
        default_course_index = torch.arange(
            prediction_gap_slots, device=gap_future.device
        ).expand_as(gap_future)
        fused_course_index = pred.get(
            "gap_course_index", default_course_index
        )
        memory_target, memory_target_valid, memory_future, memory_visible = (
            self._course_targets_for_slots(
                target["gap_geometry_gt"], gap_valid, gap_future, gap_visible,
                pred.get("propagated_gap_course_index", default_course_index),
            )
        )
        fused_target, fused_target_valid, fused_future, fused_visible = (
            self._course_targets_for_slots(
                target["gap_geometry_gt"], gap_valid, gap_future, gap_visible,
                fused_course_index,
            )
        )
        memory_error = F.smooth_l1_loss(
            pred["propagated_gap"], memory_target,
            reduction="none", beta=0.05,
        )
        memory_error = (
            memory_error * gap_field_weights
        ).sum(dim=-1) / gap_field_weights.sum()
        fused_error = F.smooth_l1_loss(
            pred["fused_gap"], fused_target,
            reduction="none", beta=0.05,
        )
        fused_error = (
            fused_error * gap_field_weights
        ).sum(dim=-1) / gap_field_weights.sum()
        memory_valid = (
            pred["propagated_confidence"].detach()
            > self.memory_supervision_confidence_threshold
        )
        fused_valid = fused_target_valid & fused_future & (
            fused_visible | (pred["fused_confidence"].detach()
                             > self.memory_supervision_confidence_threshold)
        )

        losses["gap_visual_loss"] = self._valid_mean(
            visual_error, visual_target_active
        )
        losses["gap_memory_loss"] = self._valid_mean(
            memory_error, memory_target_valid & memory_future & memory_valid
        )
        losses["gap_fused_loss"] = self._valid_mean(
            fused_error, fused_valid
        )
        # Admission is based on near/far P95 at the physical takeoff window.
        # The general robust L1 losses intentionally tolerate rare errors and
        # therefore leave a weak gradient on exactly that tail.  Add an
        # optional squared edge loss only in the configured takeoff range so
        # continued T4 training can reduce safety-critical tail error without
        # changing actor inputs or using labels at deployment time.
        takeoff_window = (
            fused_future & fused_target_valid
            & (fused_target[..., 0]
               >= self.takeoff_gap_near_min)
            & (fused_target[..., 0]
               <= self.takeoff_gap_near_max)
            & fused_valid
        )
        takeoff_edge_error = torch.square(
            pred["fused_gap"][..., (0, 2)]
            - fused_target[..., (0, 2)]
        )
        losses["gap_takeoff_loss"] = self._valid_mean(
            takeoff_edge_error.mean(dim=-1), takeoff_window
        )
        if self.gap_takeoff_tail_loss_coef > 0.0:
            # Admission uses four independent P95 values (physical Gap1/2
            # times near/far), whereas a global mean is dominated by common
            # easy frames. Optimize every group's upper tail independently.
            losses["gap_takeoff_tail_loss"] = self._grouped_tail_mean(
                takeoff_edge_error,
                takeoff_window,
                fused_course_index,
                target["gap_geometry_gt"].shape[-2],
                self.gap_takeoff_tail_fraction,
                self.gap_takeoff_gap1_weight,
            )
        if self.gap_takeoff_event_tail_loss_coef > 0.0:
            # Admission samples the first ground-to-air transition in the
            # physical takeoff window. Match that event definition instead of
            # diluting its gradient over every nearby approach frame.
            takeoff_event = self._airborne_rising_mask(
                targets.airborne_gt, masks
            )
            takeoff_event = self._select_valid_steps(
                takeoff_event, masks
            )
            takeoff_event_window = (
                takeoff_window & takeoff_event.unsqueeze(-1)
            )
            losses["gap_takeoff_event_tail_loss"] = (
                self._grouped_tail_mean(
                    takeoff_edge_error,
                    takeoff_event_window,
                    fused_course_index,
                    target["gap_geometry_gt"].shape[-2],
                    self.gap_takeoff_tail_fraction,
                    self.gap_takeoff_gap1_weight,
                )
            )
            stats["gap_takeoff_event_fraction"] = (
                takeoff_event_window.any(dim=-1).float().mean().detach()
            )
        if self.gap_course_order_loss_coef > 0.0:
            # Course IDs are tracker state, not image rank. This physical
            # invariant supplies a non-saturating penalty for rare geometry
            # swaps without adding any deployment-time privileged input.
            losses["gap_course_order_loss"] = self._course_order_hinge(
                pred["fused_gap"],
                fused_valid,
                fused_course_index,
                self.gap_course_order_margin,
            )

        if "temporal_gap_geometry" in pred:
            temporal_geometry = pred["temporal_gap_geometry"]
            temporal_confidence = pred["temporal_gap_confidence"]
            if temporal_geometry.ndim == target["gap_geometry_gt"].ndim:
                temporal_slots = temporal_geometry.shape[-2]
                valid_sequence = targets.gap_valid_gt[
                    ..., :temporal_slots
                ].bool()
                future_sequence = targets.gap_future_gt[
                    ..., :temporal_slots
                ].bool()
                visible_sequence = (
                    targets.gap_visible_gt[..., :temporal_slots].bool()
                    & valid_sequence & future_sequence
                )
                if visible_sequence.ndim == 3:
                    seen_sequence = (
                        torch.cumsum(visible_sequence.long(), dim=0) > 0
                    )
                else:
                    seen_sequence = visible_sequence
                active_sequence = (
                    seen_sequence & valid_sequence & future_sequence
                )
                temporal_active = self._select_valid_steps(
                    active_sequence, masks
                )
                temporal_target = target["gap_geometry_gt"][
                    ..., :temporal_slots, :
                ]
            else:
                # Backward-compatible single output: physical course Gap2.
                gap2_visible_sequence = (
                    targets.gap_visible_gt[..., 1].bool()
                    & targets.gap_valid_gt[..., 1].bool()
                    & targets.gap_future_gt[..., 1].bool()
                )
                if gap2_visible_sequence.ndim == 2:
                    gap2_seen_sequence = (
                        torch.cumsum(gap2_visible_sequence.long(), dim=0) > 0
                    )
                else:
                    gap2_seen_sequence = gap2_visible_sequence
                gap2_active_sequence = (
                    gap2_seen_sequence
                    & targets.gap_valid_gt[..., 1].bool()
                    & targets.gap_future_gt[..., 1].bool()
                )
                temporal_active = self._select_valid_steps(
                    gap2_active_sequence, masks
                )
                temporal_target = target["gap_geometry_gt"][..., 1, :]

            temporal_geometry_error = F.smooth_l1_loss(
                temporal_geometry,
                temporal_target,
                reduction="none", beta=0.05,
            )
            temporal_geometry_error = (
                temporal_geometry_error * gap_field_weights
            ).sum(dim=-1) / gap_field_weights.sum()
            temporal_confidence_error = F.binary_cross_entropy(
                temporal_confidence,
                temporal_active.to(temporal_confidence.dtype),
                reduction="none",
            )
            temporal_geometry_loss = self._valid_mean(
                temporal_geometry_error, temporal_active
            )
            if temporal_confidence_error.ndim == 1:
                temporal_confidence_error = (
                    temporal_confidence_error.unsqueeze(-1)
                )
                temporal_active = temporal_active.unsqueeze(-1)
            losses["temporal_gap_loss"] = (
                temporal_geometry_loss
                + self._balanced_binary_mean(
                    temporal_confidence_error,
                    temporal_active,
                    torch.ones_like(temporal_active),
                )
            )

        visibility_target = visual_target_active.float()
        visibility_loss = F.binary_cross_entropy(
            pred.get("raw_visual_confidence", pred["visual_confidence"]),
            visibility_target, reduction="none"
        )
        losses["gap_visibility_loss"] = self._balanced_binary_mean(
            visibility_loss,
            visibility_target,
            visual_supervision_mask,
        )

        both_sources_valid = memory_visible & memory_target_valid & memory_valid
        gate_visual_error = F.smooth_l1_loss(
            pred.get("reprojected_visual_gap", pred["visual_gap"]),
            memory_target, reduction="none", beta=0.05,
        )
        gate_visual_error = (
            gate_visual_error * gap_field_weights
        ).sum(dim=-1) / gap_field_weights.sum()
        oracle_gate = torch.sigmoid(
            (memory_error.detach() - gate_visual_error.detach())
            / self.gate_target_temperature
        )
        # ``reliability_gate`` is the deterministic stale-safe write decision
        # used by deployment.  Supervise the underlying learned gate instead;
        # otherwise converting that decision to a hard 0/1 mask disconnects
        # reliability_gate and dynamic_gate_encoder from this loss.
        learned_gate = pred.get(
            "learned_reliability_gate", pred["reliability_gate"]
        )
        gate_loss = F.binary_cross_entropy(
            learned_gate, oracle_gate, reduction="none"
        )
        losses["reliability_gate_loss"] = self._valid_mean(
            gate_loss, both_sources_valid
        )

        quality_loss = F.smooth_l1_loss(
            pred["depth_quality"], target["depth_quality"].float(),
            reduction="none",
        ).mean(dim=-1)
        losses["depth_quality_loss"] = quality_loss.mean()
        new_frame_loss = F.binary_cross_entropy(
            pred["depth_is_new"], target["depth_is_new"].float(),
            reduction="none",
        ).squeeze(-1)
        age_loss = F.smooth_l1_loss(
            pred["depth_frame_age"], target["depth_frame_age"].float(),
            reduction="none",
        ).squeeze(-1)
        losses["depth_frame_loss"] = (new_frame_loss + age_loss).mean()

        stats["gate_visual_weight"] = learned_gate.mean().detach()
        stats["contact_accuracy"] = (
            (pred["contact_probability"] > 0.5)
            == target["contact_state_gt"].bool()
        ).float().mean().detach()
        stats["base_height_mae"] = torch.abs(
            pred["base_height"] - target["base_height_gt"]
        ).mean().detach()
        stats["motion_uncertainty_mean"] = pred[
            "motion_uncertainty"
        ].mean().detach()
        stats["visual_gap_mae"] = self._valid_mean(
            torch.abs(
                pred["visual_gap"] - visual_target_gap
            ).mean(dim=-1),
            visual_target_active,
        ).detach()
        stats["fused_gap_mae"] = self._valid_mean(
            torch.abs(
                pred["fused_gap"] - fused_target
            ).mean(dim=-1),
            fused_valid,
        ).detach()
        oracle_gap1_weight = None
        if (
            self.gap1_teacher_action_loss_coef > 0.0
            or (
                self.gap1_action_delta_loss_coef > 0.0
                and self.gap1_action_delta_offphase_only
            )
        ):
            oracle_gap1_weight = self._gap1_oracle_phase_weight(
                targets, masks
            )
        if self.gap1_teacher_action_loss_coef > 0.0:
            # Teacher labels and simulator Gap geometry are training-only
            # supervision.  Use the immutable physical Gap1 target to decide
            # where imitation is allowed.  The previous predicted-belief
            # weight frequently reopened on Gap2 after a stale course-0 slot
            # jumped in front of the robot, so it actively taught Gap2 actions
            # to the Gap1-only adapter.  Deployment remains unchanged: the
            # actor still receives only depth, proprio history and TTBE belief.
            gap1_weight = oracle_gap1_weight
            teacher_action_error = torch.abs(
                self.actor_critic.action_mean - minibatch.action_labels
            ).mean(dim=-1)
            if teacher_action_error.shape != gap1_weight.shape:
                raise RuntimeError(
                    "Gap1 teacher-action weights do not match action steps: "
                    "{} != {}".format(
                        tuple(gap1_weight.shape),
                        tuple(teacher_action_error.shape),
                    )
                )
            losses["gap1_teacher_action_loss"] = (
                teacher_action_error * gap1_weight
            ).sum() / gap1_weight.sum().clamp_min(1.0)
            active_gap1 = gap1_weight > 0.05
            stats["gap1_teacher_action_active_fraction"] = (
                active_gap1.float().mean().detach()
            )
            stats["gap1_teacher_action_abs_mean"] = self._valid_mean(
                teacher_action_error, active_gap1
            ).detach()
            predicted_gap1_weight = predictions[
                "gap1_phase_reliability"
            ].detach()
            if masks is not None:
                predicted_gap1_weight = unpad_trajectories(
                    predicted_gap1_weight, masks
                )
            predicted_gap1_weight = predicted_gap1_weight.squeeze(-1)
            predicted_active_gap1 = predicted_gap1_weight > 0.05
            stats["gap1_teacher_predicted_false_active_fraction"] = (
                (predicted_active_gap1 & ~active_gap1).float().mean().detach()
            )
        if self.gap1_action_delta_loss_coef > 0.0:
            if not hasattr(
                self.actor_critic, "set_gap1_phase_adapter_alpha"
            ):
                raise RuntimeError(
                    "Gap1 action-delta regularization requires a local adapter"
                )
            local_alpha = float(
                self.actor_critic.gap1_phase_adapter_alpha.item()
            )
            if local_alpha <= 0.0:
                raise RuntimeError(
                    "Gap1 action-delta regularization requires local alpha > 0"
                )
            current_action = self.actor_critic.action_mean
            current_distribution = self.actor_critic.distribution
            current_predictions = predictions
            try:
                with torch.no_grad():
                    self.actor_critic.set_gap1_phase_adapter_alpha(0.0)
                    self.actor_critic.act(
                        minibatch.obs,
                        masks=minibatch.masks,
                        hidden_states=minibatch.hidden_states.actor,
                    )
                    baseline_action = (
                        self.actor_critic.action_mean.detach().clone()
                    )
            finally:
                self.actor_critic.set_gap1_phase_adapter_alpha(local_alpha)
                self.actor_critic.distribution = current_distribution
                self.actor_critic._auxiliary_predictions = current_predictions
            action_delta = current_action - baseline_action
            action_delta_error = F.smooth_l1_loss(
                current_action,
                baseline_action,
                reduction="none",
                beta=self.gap1_action_delta_beta,
            ).mean(dim=-1)
            if self.gap1_action_delta_offphase_only:
                offphase = oracle_gap1_weight <= 0.05
                losses["gap1_action_delta_loss"] = self._valid_mean(
                    action_delta_error, offphase
                )
                stats["gap1_action_delta_offphase_fraction"] = (
                    offphase.float().mean().detach()
                )
            else:
                losses["gap1_action_delta_loss"] = (
                    action_delta_error.mean()
                )
            stats["gap1_action_delta_abs_mean"] = (
                action_delta.abs().mean().detach()
            )
            stats["gap1_action_delta_abs_max"] = (
                action_delta.abs().max().detach()
            )
        return losses, inter_vars, stats
