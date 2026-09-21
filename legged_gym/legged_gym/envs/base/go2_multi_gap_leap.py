"""Multi-gap leap environment with deployment-safe temporal supervision.

The regular actor and privileged observations are intentionally left untouched.
Ground-truth poses, gap geometry, and camera timing are exposed through the
separate :meth:`get_auxiliary_supervision` interface for collection and losses.
"""

from collections import OrderedDict

import numpy as np
import torch
from isaacgym.torch_utils import get_euler_xyz

from legged_gym.envs.base.robot_field_noisy import RobotFieldNoisy
from legged_gym.utils.math import wrap_to_pi


class Go2MultiGapLeap(RobotFieldNoisy):
    """RobotFieldNoisy variant that publishes time-aligned multi-gap labels."""

    GAP_GEOMETRY_FIELDS = (
        "near_x",
        "near_y",
        "far_x",
        "far_y",
        "width",
        "depth",
        "relative_heading",
    )
    EGO_MOTION_FIELDS = (
        "delta_x_prev_gravity_base",
        "delta_y_prev_gravity_base",
        "delta_z_world",
        "delta_roll",
        "delta_pitch",
        "delta_yaw",
    )
    DEPTH_QUALITY_FIELDS = (
        "finite_ratio",
        "zero_ratio",
        "far_saturation_ratio",
        "mean",
        "std",
        "new_frame_l1_change",
    )

    def check_BarrierTrack_terrain(self):
        """Accept the native compact sequence as a BarrierTrack variant."""
        if getattr(self.cfg.terrain, "pad_unavailable_info", False):
            return self.cfg.terrain.selected in (
                "BarrierTrack",
                "CompactMultiGapTrack",
            )
        assert self.cfg.terrain.selected in (
            "BarrierTrack",
            "CompactMultiGapTrack",
        ), "This task requires a BarrierTrack-compatible terrain"
        return True

    def _init_buffers(self):
        result = super()._init_buffers()
        auxiliary_cfg = self.cfg.auxiliary_supervision
        self.max_gap_slots = int(auxiliary_cfg.max_gap_slots)
        if self.max_gap_slots < 1:
            raise ValueError("auxiliary_supervision.max_gap_slots must be positive")

        self._aux_previous_position = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        self._aux_previous_quaternion = torch.zeros(
            self.num_envs, 4, dtype=torch.float32, device=self.device
        )
        self._aux_previous_quaternion[:, 3] = 1.0
        self._aux_has_previous_pose = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        depth_shape = self.get_obs_segment_from_components(["forward_depth"])[
            "forward_depth"
        ]
        self._aux_last_new_depth = torch.zeros(
            self.num_envs, *depth_shape, dtype=torch.float32, device=self.device
        )
        self._aux_depth_quality = torch.zeros(
            self.num_envs,
            len(self.DEPTH_QUALITY_FIELDS),
            dtype=torch.float32,
            device=self.device,
        )
        self._aux_depth_is_new = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device
        )
        self._aux_depth_frame_age = torch.zeros(
            self.num_envs, 1, dtype=torch.float32, device=self.device
        )
        self._aux_depth_frame_id = torch.zeros(
            self.num_envs, 1, dtype=torch.long, device=self.device
        )
        self._auxiliary_cache = OrderedDict()
        self._compact_final_contact_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        # Outcome-driven residual PPO needs rewards that distinguish merely
        # reaching an edge from producing a controllable state for the next
        # leap.  These buffers remain simulator-side training/audit state and
        # are never appended to the deployable actor observation.
        self._compact_gap_cleared = torch.zeros(
            self.num_envs,
            self.max_gap_slots,
            dtype=torch.bool,
            device=self.device,
        )
        self._compact_gap_clear_event = torch.zeros_like(
            self._compact_gap_cleared
        )
        platform_count = max(self.max_gap_slots - 1, 0)
        self._compact_platform_stable_steps = torch.zeros(
            self.num_envs,
            platform_count,
            dtype=torch.long,
            device=self.device,
        )
        self._compact_platform_stable = torch.zeros(
            self.num_envs,
            platform_count,
            dtype=torch.bool,
            device=self.device,
        )
        self._compact_platform_stable_event = torch.zeros_like(
            self._compact_platform_stable
        )
        self._compact_course_success_event = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._dof_pos_hard_limit_streak = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        return result

    def _reset_buffers(self, env_ids):
        result = super()._reset_buffers(env_ids)
        if hasattr(self, "_aux_has_previous_pose"):
            self._aux_has_previous_pose[env_ids] = False
            self._aux_previous_position[env_ids] = 0.0
            self._aux_previous_quaternion[env_ids] = 0.0
            self._aux_previous_quaternion[env_ids, 3] = 1.0
            self._aux_last_new_depth[env_ids] = 0.0
            self._aux_depth_quality[env_ids] = 0.0
            self._aux_depth_is_new[env_ids] = False
            self._aux_depth_frame_age[env_ids] = 0.0
            self._aux_depth_frame_id[env_ids] = 0
            if hasattr(self, "_compact_final_contact_steps"):
                self._compact_final_contact_steps[env_ids] = 0
                self._compact_gap_cleared[env_ids] = False
                self._compact_gap_clear_event[env_ids] = False
                self._compact_platform_stable_steps[env_ids] = 0
                self._compact_platform_stable[env_ids] = False
                self._compact_platform_stable_event[env_ids] = False
                self._compact_course_success_event[env_ids] = False
                self._dof_pos_hard_limit_streak[env_ids] = 0
        return result

    def _post_physics_step_callback(self):
        result = super()._post_physics_step_callback()
        auxiliary_cfg = getattr(self.cfg, "auxiliary_supervision", None)
        if bool(getattr(
            auxiliary_cfg, "enable_compact_phase_rewards", False
        )):
            self._update_compact_phase_rewards()
        return result

    @torch.no_grad()
    def _compact_landing_state(self, auxiliary_cfg):
        """Return the physical stability predicate used by train and eval."""
        roll, pitch, _ = get_euler_xyz(self.base_quat)
        roll = wrap_to_pi(roll)
        pitch = wrap_to_pi(pitch)
        base_height = self.root_states[:, 2] - self.env_origins[:, 2]
        contact_count = (
            self.contact_forces[:, self.feet_indices, 2]
            > float(auxiliary_cfg.contact_force_threshold)
        ).sum(dim=1)
        return (
            (base_height >= float(getattr(
                auxiliary_cfg, "landing_min_base_height", -float("inf")
            )))
            & (base_height <= float(getattr(
                auxiliary_cfg, "landing_max_base_height", float("inf")
            )))
            & (torch.abs(roll) <= float(getattr(
                auxiliary_cfg, "landing_max_abs_roll", float("inf")
            )))
            & (torch.abs(pitch) <= float(getattr(
                auxiliary_cfg, "landing_max_abs_pitch", float("inf")
            )))
            & (contact_count >= int(getattr(
                auxiliary_cfg, "landing_min_contact_feet", 1
            )))
        )

    @torch.no_grad()
    def _update_compact_phase_rewards(self):
        """Track sparse, objective-aligned compact-course milestones."""
        if not hasattr(self.terrain, "get_compact_gap_geometry"):
            return
        auxiliary_cfg = self.cfg.auxiliary_supervision
        near, far, _, _ = self.terrain.get_compact_gap_geometry(
            self.terrain_levels, self.terrain_types
        )
        gap_count = min(far.shape[1], self.max_gap_slots)
        x = self.root_states[:, 0] - self.env_origins[:, 0]
        clear_margin = float(getattr(
            auxiliary_cfg, "phase_gap_clear_margin", 0.05
        ))
        self._compact_gap_clear_event[:] = False
        just_cleared = (
            x.unsqueeze(1) >= far[:, :gap_count] + clear_margin
        ) & (~self._compact_gap_cleared[:, :gap_count])
        self._compact_gap_clear_event[:, :gap_count] = just_cleared
        self._compact_gap_cleared[:, :gap_count] |= just_cleared

        self._compact_platform_stable_event[:] = False
        if gap_count < 2:
            return
        platform_margin = float(getattr(
            auxiliary_cfg, "phase_platform_edge_margin", clear_margin
        ))
        stable_state = self._compact_landing_state(auxiliary_cfg)
        on_platform = (
            (x.unsqueeze(1) >= far[:, :gap_count - 1] + platform_margin)
            & (x.unsqueeze(1) <= near[:, 1:gap_count] - platform_margin)
        )
        stable_platform = on_platform & stable_state.unsqueeze(1)
        self._compact_platform_stable_steps[:, :gap_count - 1] = torch.where(
            stable_platform,
            self._compact_platform_stable_steps[:, :gap_count - 1] + 1,
            torch.zeros_like(
                self._compact_platform_stable_steps[:, :gap_count - 1]
            ),
        )
        required_steps = int(getattr(
            auxiliary_cfg, "phase_platform_stable_steps", 5
        ))
        newly_stable = (
            self._compact_platform_stable_steps[:, :gap_count - 1]
            >= required_steps
        ) & (~self._compact_platform_stable[:, :gap_count - 1])
        self._compact_platform_stable_event[:, :gap_count - 1] = newly_stable
        self._compact_platform_stable[:, :gap_count - 1] |= newly_stable

    def check_termination(self):
        """Use each compact course's true final edge as its success target."""
        result = super().check_termination()
        auxiliary_cfg = getattr(self.cfg, "auxiliary_supervision", None)
        watchdog_steps = int(getattr(
            auxiliary_cfg, "dof_pos_hard_watchdog_steps", 0
        ))
        if watchdog_steps < 0:
            raise ValueError("dof_pos_hard_watchdog_steps must be non-negative")
        if watchdog_steps:
            hard_position_limits = self._formal_dof_position_limits()
            hard_limit_hit = (
                (self.dof_pos <= hard_position_limits[:, 0] + 1.0e-4)
                | (self.dof_pos >= hard_position_limits[:, 1] - 1.0e-4)
            ).any(dim=1)
            self._dof_pos_hard_limit_streak = torch.where(
                hard_limit_hit,
                self._dof_pos_hard_limit_streak + 1,
                torch.zeros_like(self._dof_pos_hard_limit_streak),
            )
            # Deployment watchdog: transient impact contacts remain allowed,
            # but a controller may not continue driving a joint at its hard
            # stop.  This state is safety-only and never enters observations.
            self.reset_buf |= (
                self._dof_pos_hard_limit_streak >= watchdog_steps
            )
        dynamic_success = bool(
            getattr(auxiliary_cfg, "dynamic_compact_success", False)
        )
        if not dynamic_success or not hasattr(
            self.terrain, "get_compact_gap_geometry"
        ):
            return result

        geometry = self.terrain.get_compact_gap_geometry(
            self.terrain_levels, self.terrain_types
        )
        final_far = geometry[1][:, -1]
        x = self.root_states[:, 0] - self.env_origins[:, 0]
        beyond_final = x >= final_far + float(
            auxiliary_cfg.final_landing_margin
        )
        stable = beyond_final & self._compact_landing_state(auxiliary_cfg)
        self._compact_final_contact_steps[stable] += 1
        self._compact_final_contact_steps[~stable] = 0

        failure = self.reset_buf & (~self.time_out_buf)
        finished = (
            self._compact_final_contact_steps
            >= int(auxiliary_cfg.final_contact_steps)
        ) & (~failure)
        self._compact_course_success_event[:] = finished
        self.success_buf |= finished
        self.time_out_buf |= finished
        self.reset_buf |= finished
        return result

    def _reward_compact_gap_clear(self):
        return self._compact_gap_clear_event.float().sum(dim=1) / self.dt

    def _reward_compact_platform_stable(self):
        return (
            self._compact_platform_stable_event.float().sum(dim=1) / self.dt
        )

    def _reward_compact_course_success(self):
        return self._compact_course_success_event.float() / self.dt

    def _reward_dof_pos_safety_margin(self):
        """Penalize crossing the formal deployment-audit position limits."""
        position_limits = self._formal_dof_position_limits()
        below = (position_limits[:, 0] - self.dof_pos).clamp_min(0.0)
        above = (self.dof_pos - position_limits[:, 1]).clamp_min(0.0)
        return (below + above).sum(dim=1)

    def _formal_dof_position_limits(self):
        """Recover the URDF hard limits exactly as the formal evaluator does."""
        position_scale = float(self.cfg.rewards.soft_dof_pos_limit)
        if not 0.0 < position_scale <= 1.0:
            raise ValueError("soft_dof_pos_limit must be in (0, 1]")
        position_mid = self.dof_pos_limits.mean(dim=1)
        hard_position_half_range = (
            self.dof_pos_limits[:, 1] - self.dof_pos_limits[:, 0]
        ) / (2.0 * position_scale)
        return torch.stack((
            position_mid - hard_position_half_range,
            position_mid + hard_position_half_range,
        ), dim=1)

    @torch.no_grad()
    def _get_forward_depth_obs(self, privileged=False):
        depth_flat = super()._get_forward_depth_obs(privileged)
        if privileged or not hasattr(self, "_aux_depth_quality"):
            return depth_flat

        depth_shape = self.get_obs_segment_from_components(["forward_depth"])[
            "forward_depth"
        ]
        depth = depth_flat.reshape(self.num_envs, *depth_shape)
        finite = torch.isfinite(depth)
        clean_depth = torch.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0)
        zero_ratio = (clean_depth <= 1.0e-6).float().mean(dim=(1, 2, 3))
        far_ratio = (clean_depth >= 1.0 - 1.0e-6).float().mean(dim=(1, 2, 3))
        finite_ratio = finite.float().mean(dim=(1, 2, 3))
        mean = clean_depth.mean(dim=(1, 2, 3))
        std = clean_depth.std(dim=(1, 2, 3), unbiased=False)

        refresh_steps = max(
            1,
            int(round(self.cfg.sensor.forward_camera.refresh_duration / self.dt)),
        )
        is_new = (self.episode_length_buf % refresh_steps) == 0
        l1_change = torch.abs(clean_depth - self._aux_last_new_depth).mean(
            dim=(1, 2, 3)
        )
        l1_change = torch.where(is_new, l1_change, torch.zeros_like(l1_change))
        if is_new.any():
            self._aux_last_new_depth[is_new] = clean_depth[is_new]
            self._aux_depth_frame_id[is_new] += 1

        self._aux_depth_quality[:] = torch.stack(
            (finite_ratio, zero_ratio, far_ratio, mean, std, l1_change), dim=-1
        )
        self._aux_depth_is_new[:, 0] = is_new
        if hasattr(self, "forward_camera_delayed_frames"):
            self._aux_depth_frame_age[:, 0] = (
                self.forward_camera_delayed_frames.float() * self.dt
            )
        else:
            self._aux_depth_frame_age[:, 0] = 0.0
        return depth_flat

    @staticmethod
    def _rpy_from_quaternion(quaternion):
        roll, pitch, yaw = get_euler_xyz(quaternion)
        return torch.stack(
            (wrap_to_pi(roll), wrap_to_pi(pitch), wrap_to_pi(yaw)), dim=-1
        )

    @torch.no_grad()
    def _get_multi_gap_ground_truth(self):
        terrain = self.terrain
        if hasattr(terrain, "get_compact_gap_geometry"):
            near_track, far_track, width, gap_depth = (
                terrain.get_compact_gap_geometry(
                    self.terrain_levels, self.terrain_types
                )
            )
            compact_count = near_track.shape[1]
            if compact_count > self.max_gap_slots:
                raise RuntimeError(
                    "Compact course contains {} gaps but max_gap_slots={}"
                    .format(compact_count, self.max_gap_slots)
                )

            def pad_slots(value):
                if value.shape[1] == self.max_gap_slots:
                    return value
                padding = torch.zeros(
                    self.num_envs,
                    self.max_gap_slots - value.shape[1],
                    dtype=value.dtype,
                    device=value.device,
                )
                return torch.cat((value, padding), dim=1)

            near_track = pad_slots(near_track)
            far_track = pad_slots(far_track)
            width = pad_slots(width)
            gap_depth = pad_slots(gap_depth)
            valid = (
                torch.arange(
                    self.max_gap_slots, device=self.device
                ).unsqueeze(0)
                < compact_count
            ).expand(self.num_envs, -1)
            near_world_x = self.env_origins[:, 0:1] + near_track
            far_world_x = self.env_origins[:, 0:1] + far_track
        else:
            track_infos = terrain.track_info_map[
                self.terrain_levels, self.terrain_types
            ]
            leap_id = terrain.track_options_id_dict["leap"]
            gap_mask = track_infos[..., 0].to(torch.long) == leap_id
            gap_counts = gap_mask.sum(dim=1)
            if torch.any(gap_counts > self.max_gap_slots):
                raise RuntimeError(
                    "go2_multi_gap_leap supports at most {} leap gaps per track; got {}"
                    .format(self.max_gap_slots, gap_counts.tolist())
                )

            block_grid = torch.arange(
                track_infos.shape[1], device=self.device
            ).unsqueeze(0).expand(self.num_envs, -1)
            gap_rank = torch.cumsum(gap_mask.to(torch.long), dim=1) - 1
            slot_grid = torch.arange(
                self.max_gap_slots, device=self.device
            ).reshape(1, 1, -1)
            slot_match = gap_mask.unsqueeze(-1) & (
                gap_rank.unsqueeze(-1) == slot_grid
            )
            block_indices = torch.where(
                slot_match,
                block_grid.unsqueeze(-1),
                torch.zeros_like(block_grid.unsqueeze(-1)),
            ).amax(dim=1)
            gather_index = block_indices.unsqueeze(-1).expand(
                -1, -1, track_infos.shape[-1]
            )
            gap_infos = torch.gather(track_infos, 1, gather_index)
            valid = (
                torch.arange(
                    self.max_gap_slots, device=self.device
                ).unsqueeze(0)
                < gap_counts.unsqueeze(-1)
            )

            near_world_x = (
                self.env_origins[:, 0:1]
                + block_indices.float() * float(terrain.env_block_length)
            )
            if hasattr(terrain, "block_obstacle_start_offset_map"):
                near_world_x = near_world_x + terrain.block_obstacle_start_offset_map[
                    self.terrain_levels.unsqueeze(-1),
                    self.terrain_types.unsqueeze(-1),
                    block_indices,
                ]
            width = gap_infos[..., 1]
            gap_depth = gap_infos[..., 2]
            far_world_x = near_world_x + width
        center_world_y = self.env_origins[:, 1:2].expand_as(near_world_x)

        root_position = self.root_states[:, :3]
        root_rpy = self._rpy_from_quaternion(self.root_states[:, 3:7])
        yaw = root_rpy[:, 2:3]
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)

        def world_to_yaw_frame(world_x, world_y):
            dx = world_x - root_position[:, 0:1]
            dy = world_y - root_position[:, 1:2]
            local_x = cos_yaw * dx + sin_yaw * dy
            local_y = -sin_yaw * dx + cos_yaw * dy
            return local_x, local_y

        near_x, near_y = world_to_yaw_frame(near_world_x, center_world_y)
        far_x, far_y = world_to_yaw_frame(far_world_x, center_world_y)
        heading = wrap_to_pi(-yaw).expand_as(near_x)
        geometry = torch.stack(
            (
                near_x,
                near_y,
                far_x,
                far_y,
                width,
                gap_depth,
                heading,
            ),
            dim=-1,
        )
        geometry = torch.where(
            valid.unsqueeze(-1), geometry, torch.zeros_like(geometry)
        )
        future = valid & (
            far_x >= -float(self.cfg.auxiliary_supervision.passed_margin)
        )
        center_x = 0.5 * (near_x + far_x)
        center_y = 0.5 * (near_y + far_y)
        center_range = torch.sqrt(center_x.square() + center_y.square())
        bearing = torch.abs(torch.atan2(center_y, center_x))
        configured_fov = self.cfg.sensor.forward_camera.horizontal_fov
        if isinstance(configured_fov, (tuple, list)):
            horizontal_fov = 0.5 * (float(configured_fov[0]) + float(configured_fov[1]))
        else:
            horizontal_fov = float(configured_fov)
        half_fov = np.deg2rad(horizontal_fov) * 0.5
        max_depth = float(self.cfg.sensor.forward_camera.depth_range[1])
        visible = (
            future
            & (center_x > 0.0)
            & (center_range <= max_depth)
            & (bearing <= half_fov)
        )
        return geometry, valid, future, visible

    @torch.no_grad()
    def _refresh_auxiliary_supervision(self):
        current_position = self.root_states[:, :3]
        current_quaternion = self.root_states[:, 3:7]
        current_rpy = self._rpy_from_quaternion(current_quaternion)

        previous_rpy = self._rpy_from_quaternion(self._aux_previous_quaternion)
        world_delta = current_position - self._aux_previous_position
        previous_yaw = previous_rpy[:, 2]
        cos_yaw = torch.cos(previous_yaw)
        sin_yaw = torch.sin(previous_yaw)
        local_delta = torch.stack(
            (
                cos_yaw * world_delta[:, 0] + sin_yaw * world_delta[:, 1],
                -sin_yaw * world_delta[:, 0] + cos_yaw * world_delta[:, 1],
                world_delta[:, 2],
            ),
            dim=-1,
        )
        angular_delta = wrap_to_pi(current_rpy - previous_rpy)
        ego_motion = torch.cat((local_delta, angular_delta), dim=-1)
        ego_motion[~self._aux_has_previous_pose] = 0.0
        motion_valid = self._aux_has_previous_pose.unsqueeze(-1).clone()

        gap_geometry, gap_valid, gap_future, gap_visible = (
            self._get_multi_gap_ground_truth()
        )
        track_position = current_position - self.env_origins
        base_pose_track = torch.cat((track_position, current_rpy), dim=-1)
        base_pose_world = torch.cat((current_position, current_quaternion), dim=-1)
        contact_force_threshold = float(
            self.cfg.auxiliary_supervision.contact_force_threshold
        )
        current_contact = (
            self.contact_forces[:, self.feet_indices, 2]
            > contact_force_threshold
        )
        previous_contact = (
            self.last_contact_forces[:, self.feet_indices, 2]
            > contact_force_threshold
        )
        # One-step filtering is consistent with the base locomotion rewards and
        # suppresses single-frame PhysX contact dropouts on triangle edges.
        contact_state = current_contact | previous_contact
        contact_count = contact_state.sum(dim=-1, keepdim=True)
        airborne = contact_count < 2
        if self.max_gap_slots >= 2:
            between_gap_platform = (
                gap_valid[:, 0:1]
                & gap_valid[:, 1:2]
                & (gap_geometry[:, 0, 2:3] <= 0.0)
                & (gap_geometry[:, 1, 0:1] >= 0.0)
            )
        else:
            between_gap_platform = torch.zeros(
                self.num_envs, 1, dtype=torch.bool, device=self.device
            )

        auxiliary_fields = OrderedDict(
            base_pose_world=base_pose_world,
            base_pose_track=base_pose_track,
            base_height_gt=track_position[:, 2:3],
            contact_state_gt=contact_state,
            contact_count_gt=contact_count,
            airborne_gt=airborne,
            between_gap_platform_gt=between_gap_platform,
            ego_motion_gt=ego_motion,
            ego_motion_valid=motion_valid,
            gap_geometry_gt=gap_geometry,
            gap_valid_gt=gap_valid,
            gap_future_gt=gap_future,
            gap_visible_gt=gap_visible,
            depth_quality=self._aux_depth_quality.clone(),
            depth_is_new=self._aux_depth_is_new.clone(),
            depth_frame_age=self._aux_depth_frame_age.clone(),
            depth_frame_id=self._aux_depth_frame_id.clone(),
            episode_step=self.episode_length_buf.unsqueeze(-1).clone(),
        )
        auxiliary_cfg = self.cfg.auxiliary_supervision
        if bool(getattr(
            auxiliary_cfg,
            "include_robot_config_supervision",
            False,
        )):
            if not hasattr(self, "robot_config_buffer"):
                raise RuntimeError(
                    "robot-config supervision was requested but its buffer "
                    "was not initialized"
                )
            nominal_com = torch.as_tensor(
                auxiliary_cfg.nominal_base_com,
                dtype=self.robot_config_buffer.dtype,
                device=self.device,
            )
            com_scale = torch.as_tensor(
                auxiliary_cfg.base_com_scale,
                dtype=self.robot_config_buffer.dtype,
                device=self.device,
            )
            if nominal_com.shape != (3,) or com_scale.shape != (3,):
                raise ValueError(
                    "nominal_base_com and base_com_scale must contain 3 values"
                )
            if torch.any(com_scale <= 0.0):
                raise ValueError("base_com_scale values must be positive")
            friction_scale = float(auxiliary_cfg.friction_scale)
            added_mass_scale = float(auxiliary_cfg.added_mass_scale)
            motor_strength_scale = float(auxiliary_cfg.motor_strength_scale)
            if min(
                friction_scale,
                added_mass_scale,
                motor_strength_scale,
            ) <= 0.0:
                raise ValueError(
                    "robot-config normalization scales must be positive"
                )
            robot_config = self.robot_config_buffer
            dynamics_config = torch.cat((
                (
                    robot_config[:, 0:1]
                    - float(auxiliary_cfg.nominal_friction)
                ) / friction_scale,
                (robot_config[:, 1:4] - nominal_com) / com_scale,
                (
                    robot_config[:, 4:5]
                    - float(auxiliary_cfg.nominal_base_mass)
                    - float(auxiliary_cfg.added_mass_center)
                ) / added_mass_scale,
                (
                    robot_config[:, 5:]
                    - float(auxiliary_cfg.motor_strength_center)
                ) / motor_strength_scale,
            ), dim=-1).clamp(-1.0, 1.0)
            # This 17-D target is loss-only: friction, COM offset, added mass
            # and twelve motor-strength offsets.  It is never appended to the
            # actor or critic observations.
            auxiliary_fields["dynamics_config_gt"] = dynamics_config

        self._auxiliary_cache = auxiliary_fields

        self._aux_previous_position[:] = current_position
        self._aux_previous_quaternion[:] = current_quaternion
        self._aux_has_previous_pose[:] = True

    def compute_observations(self):
        super().compute_observations()
        if hasattr(self, "_auxiliary_cache"):
            self._refresh_auxiliary_supervision()

    @torch.no_grad()
    def get_auxiliary_supervision(self):
        """Return a snapshot aligned with the current actor observation."""

        if not self._auxiliary_cache:
            self._refresh_auxiliary_supervision()
        return OrderedDict(
            (name, value.clone()) for name, value in self._auxiliary_cache.items()
        )

    def get_auxiliary_supervision_spec(self):
        """Describe tensor semantics without exposing any field to the actor."""

        configured_spacing = self.cfg.auxiliary_supervision.gap_spacing
        gap_spacing = (
            list(map(float, configured_spacing))
            if isinstance(configured_spacing, (tuple, list))
            else float(configured_spacing)
        )
        return OrderedDict(
            coordinate_frame="gravity-aligned yaw frame; ego translation uses previous yaw frame",
            gap_geometry_fields=list(self.GAP_GEOMETRY_FIELDS),
            ego_motion_fields=list(self.EGO_MOTION_FIELDS),
            depth_quality_fields=list(self.DEPTH_QUALITY_FIELDS),
            contact_state_fields=list(self.feet_names),
            base_height_definition="base z relative to BarrierTrack environment origin",
            contact_force_threshold=float(
                self.cfg.auxiliary_supervision.contact_force_threshold
            ),
            contact_filter="current OR previous physics-step vertical force",
            max_gap_slots=self.max_gap_slots,
            gap_spacing=gap_spacing,
            gap_order=(
                "ascending CompactMultiGapTrack physical edge"
                if hasattr(self.terrain, "get_compact_gap_geometry")
                else "ascending BarrierTrack block index"
            ),
            visibility="geometric horizontal-FOV and depth-range mask; not an occlusion label",
            actor_observation_unchanged=True,
            privileged_observation_unchanged=True,
            dynamics_config_fields=(
                [
                    "friction",
                    "com_offset_x",
                    "com_offset_y",
                    "com_offset_z",
                    "added_mass",
                ] + [
                    "motor_strength_{}".format(name)
                    for name in self.dof_names
                ]
                if bool(getattr(
                    self.cfg.auxiliary_supervision,
                    "include_robot_config_supervision",
                    False,
                )) else None
            ),
        )
