"""Privileged compact multi-gap teacher task with gap-indexed phase rewards."""

import torch

from legged_gym.envs.base.legged_robot_field import LeggedRobotField


class Go2CompactMultiGapTeacher(LeggedRobotField):
    """Train the original privileged leap policy on a compact gap sequence."""

    def check_BarrierTrack_terrain(self):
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
        super()._init_buffers()
        geometry = self.terrain.get_compact_gap_geometry(
            self.terrain_levels, self.terrain_types
        )
        self.compact_gap_near = geometry[0].clone()
        self.compact_gap_far = geometry[1].clone()
        self.compact_gap_width = geometry[2].clone()
        self.compact_gap_depth = geometry[3].clone()
        self.num_compact_gaps = self.compact_gap_near.shape[1]

        gap_shape = (self.num_envs, self.num_compact_gaps)
        platform_shape = (self.num_envs, self.num_compact_gaps - 1)
        self.compact_gap_cleared = torch.zeros(
            gap_shape, dtype=torch.bool, device=self.device
        )
        self.compact_gap_clear_event = torch.zeros_like(self.compact_gap_cleared)
        self.compact_platform_touched = torch.zeros(
            platform_shape, dtype=torch.bool, device=self.device
        )
        self.compact_platform_touch_event = torch.zeros_like(
            self.compact_platform_touched
        )
        self.compact_next_takeoff = torch.zeros_like(
            self.compact_platform_touched
        )
        self.compact_next_takeoff_event = torch.zeros_like(
            self.compact_platform_touched
        )
        self.compact_touchdown_step = torch.zeros(
            platform_shape, dtype=torch.long, device=self.device
        )
        self.compact_takeoff_delay_sum = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self.compact_previous_contact = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.compact_final_contact_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.compact_course_success = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.compact_course_success_event = torch.zeros_like(
            self.compact_course_success
        )

    def _post_physics_step_callback(self):
        result = super()._post_physics_step_callback()
        self._update_compact_gap_phase()
        return result

    @torch.no_grad()
    def _update_compact_gap_phase(self):
        x = self.root_states[:, 0] - self.env_origins[:, 0]
        any_contact = torch.any(
            self.contact_forces[:, self.feet_indices, 2]
            > self.cfg.compact_teacher.contact_force_threshold,
            dim=1,
        )
        takeoff = (~any_contact) & self.compact_previous_contact

        self.compact_gap_clear_event[:] = False
        clear_margin = self.cfg.compact_teacher.clear_margin
        for gap_index in range(self.num_compact_gaps):
            event = (
                (x >= self.compact_gap_far[:, gap_index] + clear_margin)
                & (~self.compact_gap_cleared[:, gap_index])
            )
            self.compact_gap_clear_event[:, gap_index] = event
            self.compact_gap_cleared[:, gap_index] |= event

        self.compact_platform_touch_event[:] = False
        self.compact_next_takeoff_event[:] = False
        edge_margin = self.cfg.compact_teacher.platform_edge_margin
        for platform_index in range(self.num_compact_gaps - 1):
            on_platform = (
                (x >= self.compact_gap_far[:, platform_index] + edge_margin)
                & (
                    x
                    <= self.compact_gap_near[:, platform_index + 1]
                    - edge_margin
                )
            )
            touch_event = (
                any_contact
                & on_platform
                & self.compact_gap_cleared[:, platform_index]
                & (~self.compact_platform_touched[:, platform_index])
            )
            self.compact_platform_touch_event[:, platform_index] = touch_event
            self.compact_platform_touched[:, platform_index] |= touch_event
            self.compact_touchdown_step[touch_event, platform_index] = (
                self.episode_length_buf[touch_event]
            )

            max_takeoff_x = (
                self.compact_gap_near[:, platform_index + 1]
                + self.cfg.compact_teacher.takeoff_edge_tolerance
            )
            takeoff_event = (
                takeoff
                & self.compact_platform_touched[:, platform_index]
                & (~self.compact_next_takeoff[:, platform_index])
                & (x <= max_takeoff_x)
            )
            self.compact_next_takeoff_event[:, platform_index] = takeoff_event
            self.compact_next_takeoff[:, platform_index] |= takeoff_event
            delay_steps = (
                self.episode_length_buf
                - self.compact_touchdown_step[:, platform_index]
            ).clamp(min=0)
            self.compact_takeoff_delay_sum[takeoff_event] += (
                delay_steps[takeoff_event].float() * self.dt
            )

        beyond_final_gap = (
            x
            >= self.compact_gap_far[:, -1]
            + self.cfg.compact_teacher.final_landing_margin
        )
        final_contact = (
            self.compact_gap_cleared[:, -1] & beyond_final_gap & any_contact
        )
        self.compact_final_contact_steps[final_contact] += 1
        self.compact_final_contact_steps[~final_contact] = 0
        self.compact_course_success_event[:] = (
            (self.compact_final_contact_steps >= self.cfg.compact_teacher.final_contact_steps)
            & (~self.compact_course_success)
        )
        self.compact_course_success |= self.compact_course_success_event
        self.compact_previous_contact[:] = any_contact

    def check_termination(self):
        result = super().check_termination()
        failure = self.reset_buf & (~self.time_out_buf)
        finished = self.compact_course_success_event & (~failure)
        self.success_buf |= finished
        self.time_out_buf |= finished
        self.reset_buf |= finished
        return result

    def _reset_buffers(self, env_ids):
        result = super()._reset_buffers(env_ids)
        if hasattr(self, "compact_gap_cleared"):
            self.compact_gap_cleared[env_ids] = False
            self.compact_gap_clear_event[env_ids] = False
            self.compact_platform_touched[env_ids] = False
            self.compact_platform_touch_event[env_ids] = False
            self.compact_next_takeoff[env_ids] = False
            self.compact_next_takeoff_event[env_ids] = False
            self.compact_touchdown_step[env_ids] = 0
            self.compact_takeoff_delay_sum[env_ids] = 0.0
            self.compact_previous_contact[env_ids] = False
            self.compact_final_contact_steps[env_ids] = 0
            self.compact_course_success[env_ids] = False
            self.compact_course_success_event[env_ids] = False
        return result

    def _fill_extras(self, env_ids):
        result = super()._fill_extras(env_ids)
        if len(env_ids) == 0 or not hasattr(self, "compact_gap_cleared"):
            return result
        episode = self.extras["episode"]
        episode["compact_gaps_cleared"] = (
            self.compact_gap_cleared[env_ids].float().sum(dim=1).mean().cpu()
        )
        if self.num_compact_gaps > 1:
            episode["compact_platform_touch_ratio"] = (
                self.compact_platform_touched[env_ids].float().mean().cpu()
            )
            episode["compact_next_takeoff_ratio"] = (
                self.compact_next_takeoff[env_ids].float().mean().cpu()
            )
        else:
            # There is no intermediate platform in a one-Gap audit.
            episode["compact_platform_touch_ratio"] = torch.tensor(0.0)
            episode["compact_next_takeoff_ratio"] = torch.tensor(0.0)
        episode["compact_takeoff_delay_s"] = (
            self.compact_takeoff_delay_sum[env_ids].mean().cpu()
        )
        episode["compact_course_success_ratio"] = (
            self.compact_course_success[env_ids].float().mean().cpu()
        )
        return result

    def _reward_compact_gap_clear(self):
        return self.compact_gap_clear_event.float().sum(dim=1) / self.dt

    def _reward_compact_platform_touchdown(self):
        return self.compact_platform_touch_event.float().sum(dim=1) / self.dt

    def _reward_compact_next_takeoff(self):
        return self.compact_next_takeoff_event.float().sum(dim=1) / self.dt

    def _reward_compact_course_success(self):
        return self.compact_course_success_event.float() / self.dt

    def _reward_compact_platform_delay(self):
        active = self.compact_platform_touched & (~self.compact_next_takeoff)
        delay = (
            self.episode_length_buf.unsqueeze(1)
            - self.compact_touchdown_step
        ).clamp(min=0).float() * self.dt
        grace = self.cfg.compact_teacher.takeoff_delay_grace_s
        return (torch.clamp(delay - grace, min=0.0) * active.float()).sum(dim=1)
