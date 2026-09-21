import numpy as np
from isaacgym.torch_utils import get_euler_xyz, tf_apply, tf_inverse, torch_rand_float
from isaacgym import gymtorch, gymapi, gymutil
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.terrain import get_terrain_cls
from legged_gym.utils.observation import get_obs_slice
from .legged_robot_config import LeggedRobotCfg

class LeggedRobotFieldMixin:
    """ NOTE: Most of this class implementation does not depend on the terrain. Check where
    `check_BarrierTrack_terrain` is called to remove the dependency of BarrierTrack terrain.
    """
    def __init__(self, cfg: LeggedRobotCfg, sim_params, physics_engine, sim_device, headless):
        print("Using LeggedRobotField.__init__, num_obs and num_privileged_obs will be computed instead of assigned.")
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        
    def check_BarrierTrack_terrain(self):
        if getattr(self.cfg.terrain, "pad_unavailable_info", False):
            return self.cfg.terrain.selected == "BarrierTrack"
        assert self.cfg.terrain.selected == "BarrierTrack", "This implementation is only for BarrierTrack terrain"
        return True

    ##### Working on simulation steps #####
    def check_termination(self):
        """
        检查并标记需要重置的环境。

        此函数扩展了父类的 `check_termination` 方法，增加了更复杂的终止条件。
        它会修改 `self.reset_buf`，将满足终止条件的环境标记为 True。

        主要检查以下条件：
        1. 基础终止条件（通过调用 `super().check_termination()`）。
        2. 姿态限制：过大的翻滚角（roll）或俯仰角（pitch）。
        3. 高度限制：过低（z_low）或过高（z_high）的高度。
        4. 成功到达终点：在 BarrierTrack 地形中，如果机器人走完了整个赛道。

        一个关键特性是，对于 BarrierTrack 地形，翻滚角、俯仰角和高度的终止阈值
        可以根据机器人当前所处的障碍物类型动态变化，从而实现更精细的控制。

        Returns:
            torch.Tensor: 从父类 `check_termination` 方法返回的终止标志，
                          但此函数的主要作用是修改 `self.reset_buf`。
        """
        # 首先调用父类的检查方法，保留基础的终止条件
        return_ = super().check_termination()
        # 如果配置中没有 "termination" 部分，则直接返回
        if not hasattr(self.cfg, "termination"): return return_
        if not hasattr(self, "success_buf"):
            self.success_buf = torch.zeros(self.num_envs, dtype= torch.bool, device= self.device)
        self.success_buf[:] = False
        
        # --- 1. 获取机器人状态 --- #
        # 获取基座的欧拉角 (翻滚角, 俯仰角, 偏航角)
        r, p, y = get_euler_xyz(self.base_quat)
        # 将翻滚角和俯仰角归一化到 (-pi, pi) 范围
        r[r > np.pi] -= np.pi * 2
        p[p > np.pi] -= np.pi * 2
        # 计算相对于环境起点的基座高度
        z = self.root_states[:, 2] - self.env_origins[:, 2]

        # --- 2. （可选）获取当前所处的障碍物类型 --- #
        # 如果配置了基于障碍物的终止条件，并且是 BarrierTrack 地形
        if getattr(self.cfg.termination, "check_obstacle_conditioned_threshold", False) and self.check_BarrierTrack_terrain():
            if hasattr(self, "volume_sample_points"):
                self.refresh_volume_sample_points()
                stepping_obstacle_info = self.terrain.get_stepping_obstacle_info(self.volume_sample_points.view(-1, 3))
            else:
                stepping_obstacle_info = self.terrain.get_stepping_obstacle_info(self.root_states[:, :3])
            stepping_obstacle_info = stepping_obstacle_info.view(self.num_envs, -1, stepping_obstacle_info.shape[-1])
            # 获取机器人当前所处的障碍物ID，以便应用不同的终止阈值
            robot_stepping_obstacle_id = torch.max(stepping_obstacle_info[:, :, 0], dim= -1)[0]
        
        # --- 3. 检查各项终止条件 --- #
        # 检查翻滚角 (roll) 是否超出阈值
        if "roll" in self.cfg.termination.termination_terms:
            if "robot_stepping_obstacle_id" in locals():
                # a. 应用默认阈值（当不在任何特殊障碍物上时）
                r_term_buff = torch.abs(r[robot_stepping_obstacle_id == 0]) > \
                    self.cfg.termination.roll_kwargs["threshold"]
                self.reset_buf[robot_stepping_obstacle_id == 0] |= r_term_buff
                # b. 为每种配置了特定阈值的障碍物应用其专属阈值
                for obstacle_name, obstacle_id in self.terrain.track_options_id_dict.items():
                    if (obstacle_name + "_threshold") in self.cfg.termination.roll_kwargs:
                        env_selection_mask = robot_stepping_obstacle_id == obstacle_id
                        r_term_buff = torch.abs(r[env_selection_mask]) > \
                            self.cfg.termination.roll_kwargs[obstacle_name + "_threshold"]
                        self.reset_buf[env_selection_mask] |= r_term_buff
            else:
                # 如果不区分障碍物，则应用全局阈值
                r_term_buff = torch.abs(r) > self.cfg.termination.roll_kwargs["threshold"]
                self.reset_buf |= r_term_buff
        
        # 检查俯仰角 (pitch)，逻辑同翻滚角
        if "pitch" in self.cfg.termination.termination_terms:
            if "robot_stepping_obstacle_id" in locals():
                p_term_buff = torch.abs(p[robot_stepping_obstacle_id == 0]) > \
                    self.cfg.termination.pitch_kwargs["threshold"]
                self.reset_buf[robot_stepping_obstacle_id == 0] |= p_term_buff
                for obstacle_name, obstacle_id in self.terrain.track_options_id_dict.items():
                    if (obstacle_name + "_threshold") in self.cfg.termination.pitch_kwargs:
                        env_selection_mask = robot_stepping_obstacle_id == obstacle_id
                        p_term_buff = torch.abs(p[env_selection_mask]) > \
                            self.cfg.termination.pitch_kwargs[obstacle_name + "_threshold"]
                        self.reset_buf[env_selection_mask] |= p_term_buff
            else:
                p_term_buff = torch.abs(p) > self.cfg.termination.pitch_kwargs["threshold"]
                self.reset_buf |= p_term_buff
        
        # 检查高度过低 (z_low)，逻辑同上
        if "z_low" in self.cfg.termination.termination_terms:
            if "robot_stepping_obstacle_id" in locals():
                z_low_term_buff = z[robot_stepping_obstacle_id == 0] < \
                    self.cfg.termination.z_low_kwargs["threshold"]
                self.reset_buf[robot_stepping_obstacle_id == 0] |= z_low_term_buff
                for obstacle_name, obstacle_id in self.terrain.track_options_id_dict.items():
                    if (obstacle_name + "_threshold") in self.cfg.termination.z_low_kwargs:
                        env_selection_mask = robot_stepping_obstacle_id == obstacle_id
                        z_low_term_buff = z[env_selection_mask] < \
                            self.cfg.termination.z_low_kwargs[obstacle_name + "_threshold"]
                        self.reset_buf[env_selection_mask] |= z_low_term_buff
            else:
                z_low_term_buff = z < self.cfg.termination.z_low_kwargs["threshold"]
                self.reset_buf |= z_low_term_buff
        
        # 检查高度过高 (z_high)，通常表示机器人翻倒或不稳定
        if "z_high" in self.cfg.termination.termination_terms:
            z_high_term_buff = z > self.cfg.termination.z_high_kwargs["threshold"]
            self.reset_buf |= z_high_term_buff
        
        # 检查是否到达赛道终点（成功终止）
        if getattr(self.cfg.termination, "timeout_at_finished", False) and self.check_BarrierTrack_terrain():
            x = self.root_states[:, 0] - self.env_origins[:, 0]
            # 判断是否超过赛道总长度
            failure_buffer = self.reset_buf & (~self.time_out_buf)
            success_pos_x = getattr(
                self.cfg.termination,
                "success_pos_x",
                self.terrain.env_block_length * self.terrain.n_blocks_per_track,
            )
            finished_buffer = (x > success_pos_x) & (~failure_buffer)
            self.success_buf |= finished_buffer
            # 将到达终点的环境标记为超时和重置
            self.time_out_buf |= finished_buffer
            self.reset_buf |= finished_buffer
        
        # 返回父类的检查结果（此函数主要通过就地修改 self.reset_buf 来生效）
        return return_

    def _fill_extras(self, env_ids):
        return_ = super()._fill_extras(env_ids)

        self.extras["episode"]["n_obstacle_passed"] = 0.
        with torch.no_grad():
            pos_x = self.root_states[env_ids, 0] - self.env_origins[env_ids, 0]
            self.extras["episode"]["pos_x"] = pos_x
            if hasattr(self, "success_buf"):
                self.extras["episode"]["success_ratio"] = self.success_buf[env_ids].float().mean().cpu()
                if self.cfg.env.send_timeouts:
                    self.extras["successes"] = self.success_buf
            if self.check_BarrierTrack_terrain():
                self.extras["episode"]["n_obstacle_passed"] = torch.mean(torch.clip(
                    torch.div(pos_x, self.terrain.env_block_length, rounding_mode= "floor") - 1,
                    min= 0.0,
                )).cpu()
                
                terrain_type_names = self.terrain.get_terrain_type_names(self.terrain_types[env_ids])
                if not terrain_type_names is None:
                    # record terrain level for each terrain types
                    for name in self.terrain.available_terrain_type_names:
                        terrain_levels = [
                            self.terrain_levels[env_ids[i]] \
                            for i in range(len(env_ids)) \
                            if terrain_type_names[i] == name
                        ]
                        timeouts_count = 0
                        for i in range(len(env_ids)):
                            if terrain_type_names[i] == name and self.time_out_buf[env_ids[i]]:
                                timeouts_count += 1
                        if len(terrain_levels) > 0:
                            terrain_levels = torch.stack(terrain_levels).float()
                            self.extras["episode"]["terrain_level_" + name] = torch.mean(terrain_levels).cpu()
                            self.extras["episode"]["terrain_level_" + name + "_max"] = torch.max(terrain_levels).cpu()
                            self.extras["episode"]["terrain_level_" + name + "_min"] = torch.min(terrain_levels).cpu()
                            self.extras["episode"]["num_terminated_" + name] = len(terrain_levels)
                            self.extras["episode"]["num_timeouts_" + name] = timeouts_count
                        else:
                            self.extras["episode"]["terrain_level_" + name] = torch.nan
                            self.extras["episode"]["terrain_level_" + name + "_max"] = torch.nan
                            self.extras["episode"]["terrain_level_" + name + "_min"] = torch.nan
                            self.extras["episode"]["num_terminated_" + name] = torch.nan
                            self.extras["episode"]["num_timeouts_" + name] = torch.nan
        
        return return_

    def _post_physics_step_callback(self):
        return_ = super()._post_physics_step_callback()

        with torch.no_grad():
            pos_x = self.root_states[:, 0] - self.env_origins[:, 0]
            pos_y = self.root_states[:, 1] - self.env_origins[:, 1]
            if self.check_BarrierTrack_terrain():
                self.extras["episode"]["n_obstacle_passed"] = torch.mean(torch.clip(
                    torch.div(pos_x, self.terrain.env_block_length, rounding_mode= "floor") - 1,
                    min= 0.0,
                )).cpu()

        if getattr(self.cfg.commands, "is_goal_based", False):
            self._update_command_by_terrain_goal()

        return return_
    
    def _resample_commands(self, env_ids):
        return_ = super()._resample_commands(env_ids)
        if getattr(self.cfg.commands, "is_goal_based", False):
            self.sampled_x_cmd_buffer[env_ids] = self.commands[env_ids, 0]
        return return_
    
    def _push_robots(self):
        if (not getattr(self.cfg.domain_rand, "push_on_terrain_types", None) is None) and self.check_BarrierTrack_terrain():
            # must use BarrierTrack terrain
            terrain_type_names = self.terrain.get_terrain_type_names(self.terrain_types) # len = n_envs
            if not terrain_type_names is None:
                push_masks = torch.zeros(self.num_envs, dtype= torch.bool, device= self.device)
                for env_i in range(self.num_envs):
                    if terrain_type_names[env_i] in self.cfg.domain_rand.push_on_terrain_types:
                        push_masks[env_i] = True
                if torch.any(push_masks):
                    max_vel = self.cfg.domain_rand.max_push_vel_xy
                    self.root_states[push_masks, 7:9] = \
                        torch_rand_float(
                            -max_vel,
                            max_vel,
                            (push_masks.sum(), 2),
                            device= self.device,
                        ) # lin vel x/y
                    self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.all_root_states))
                return
        # return using super()._push_robots() if not all conditions are met
        return super()._push_robots()
    
    def _get_terrain_curriculum_move(self, env_ids):
        """
        根据机器人的表现，判断是否应该调整地形课程的难度。

        此函数决定对于给定的环境，是应该增加难度（move_up）还是降低难度（move_down）。
        它主要包含两种逻辑：
        1.  对于非 BarrierTrack 地形或简单课程：主要基于机器人移动的距离来判断。
            - 如果机器人移动了足够远的距离，则增加难度。
            - 如果机器人移动距离很短但仍在尝试移动（有速度指令），则认为其卡住了，降低难度。
        2.  对于 BarrierTrack 地形：使用更复杂的逻辑，不仅考虑移动距离，还考虑
            机器人与障碍物的碰撞程度（穿透体积和深度）。
            - 只有当机器人成功移动了足够远，并且碰撞惩罚低于某个阈值时，才增加难度。
            - 如果机器人未能移动足够远，或者碰撞惩罚过高，则降低难度。

        Args:
            env_ids (torch.Tensor): 需要判断的环境 ID。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 一个元组，包含两个布尔张量：
                - move_up (torch.Tensor): 指示哪些环境的难度应该增加。
                - move_down (torch.Tensor): 指示哪些环境的难度应该降低。
        """
        # --- 1. 基于距离的初步判断 --- #
        # 计算机器人从起点开始在 xy 平面上的移动距离
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        # 如果移动距离超过一个地形块长度的 1.5 倍，则认为成功移动
        moved = distance > (self.terrain.env_block_length * 1.5)
        # 如果移动距离小于一个地形块，但仍有前进指令，则认为可能被卡住
        less_moved = torch.logical_and(
            distance < self.terrain.env_block_length,
            torch.norm(self.commands[env_ids, :2], dim= 1) > self.cfg.commands.lin_cmd_cutoff,
        )

        # --- 2. 根据地形类型选择课程逻辑 --- #
        # 如果不是 BarrierTrack 地形，或未启用特定的身体采样，则使用简单的基于距离的课程
        if not (self.cfg.terrain.selected == "BarrierTrack" and hasattr(self, "body_sample_indices")):
            if getattr(self.cfg.curriculum, "no_moveup_when_fall", False):
                # 如果配置了“摔倒时不增加难度”，则只有在未超时的情况下才增加难度
                move_up = moved & self.time_out_buf[env_ids]
            else:
                move_up = moved
            move_down = less_moved
            return move_up, move_down
        
        # --- 3. BarrierTrack 地形的专属高级课程逻辑 --- #
        # 获取机器人已通过的障碍物深度，作为更精细的进度衡量标准
        passed_depths = self.terrain.get_passed_obstacle_depths(
            self.terrain_levels[env_ids],
            self.terrain_types[env_ids],
            self.volume_sample_points[env_ids, :, 0].max(-1)[0], # 使用最远的采样点作为进度
        ) + 1e-12 # 加上一个极小值防止除以零

        # 初始化碰撞检查标志
        p_v_ok = p_d_ok = 1
        p_v_too_much = p_d_too_much = 0
        
        # 检查“穿透体积”惩罚
        if "penetrate_volume" in self.episode_sums:
            p_v = self.episode_sums["penetrate_volume"][env_ids]
            # 将惩罚按通过深度和奖励缩放进行归一化，得到单位进度的平均惩罚
            p_v_normalized = p_v / passed_depths / self.reward_scales["penetrate_volume"]
            # 如果归一化惩罚低于“更难”阈值，则认为表现良好
            p_v_ok = p_v_normalized < self.cfg.curriculum.penetrate_volume_threshold_harder
            # 如果归一化惩罚高于“更容易”阈值，则认为表现糟糕
            p_v_too_much = p_v_normalized > self.cfg.curriculum.penetrate_volume_threshold_easier
        
        # 检查“穿透深度”惩罚，逻辑同上
        if "penetrate_depth" in self.episode_sums:
            p_d = self.episode_sums["penetrate_depth"][env_ids]
            p_d_normalized = p_d / passed_depths / self.reward_scales["penetrate_depth"]
            p_d_ok = p_d_normalized < self.cfg.curriculum.penetrate_depth_threshold_harder
            p_d_too_much = p_d_normalized > self.cfg.curriculum.penetrate_depth_threshold_easier

        # 综合判断：只有成功移动且碰撞惩罚都达标时，才增加难度
        move_up = p_v_ok * p_d_ok * moved
        # 如果未能成功移动，或任何一项碰撞惩罚过高，则降低难度
        move_down = ((~moved) + p_v_too_much + p_d_too_much).to(bool)
        
        return move_up, move_down

    ##### Dealing with observations #####
    def _init_buffers(self):
        super()._init_buffers()

        # projected gravity bias (if needed)
        if getattr(self.cfg.domain_rand, "randomize_gravity_bias", False):
            print("Initializing gravity bias for domain randomization")
            # add cross trajectory domain randomization on projected gravity bias
            # uniform sample from range
            self.gravity_bias = torch.rand(self.num_envs, 3, dtype= torch.float, device= self.device, requires_grad= False)
            self.gravity_bias[:, 0] *= self.cfg.domain_rand.gravity_bias_range["x"][1] - self.cfg.domain_rand.gravity_bias_range["x"][0]
            self.gravity_bias[:, 0] += self.cfg.domain_rand.gravity_bias_range["x"][0]
            self.gravity_bias[:, 1] *= self.cfg.domain_rand.gravity_bias_range["y"][1] - self.cfg.domain_rand.gravity_bias_range["y"][0]
            self.gravity_bias[:, 1] += self.cfg.domain_rand.gravity_bias_range["y"][0]
            self.gravity_bias[:, 2] *= self.cfg.domain_rand.gravity_bias_range["z"][1] - self.cfg.domain_rand.gravity_bias_range["z"][0]
            self.gravity_bias[:, 2] += self.cfg.domain_rand.gravity_bias_range["z"][0]

        if getattr(self.cfg.commands, "is_goal_based", False):
            # store sampled commands for original x velocity
            self.sampled_x_cmd_buffer = torch.zeros(self.num_envs, dtype= torch.float, device= self.device, requires_grad= False)

    def _reset_buffers(self, env_ids):
        return_ = super()._reset_buffers(env_ids)

        if getattr(self.cfg.domain_rand, "randomize_gravity_bias", False):
            assert hasattr(self, "gravity_bias")
            self.gravity_bias[env_ids] = torch.rand_like(self.gravity_bias[env_ids])
            self.gravity_bias[env_ids, 0] *= self.cfg.domain_rand.gravity_bias_range["x"][1] - self.cfg.domain_rand.gravity_bias_range["x"][0]
            self.gravity_bias[env_ids, 0] += self.cfg.domain_rand.gravity_bias_range["x"][0]
            self.gravity_bias[env_ids, 1] *= self.cfg.domain_rand.gravity_bias_range["y"][1] - self.cfg.domain_rand.gravity_bias_range["y"][0]
            self.gravity_bias[env_ids, 1] += self.cfg.domain_rand.gravity_bias_range["y"][0]
            self.gravity_bias[env_ids, 2] *= self.cfg.domain_rand.gravity_bias_range["z"][1] - self.cfg.domain_rand.gravity_bias_range["z"][0]
            self.gravity_bias[env_ids, 2] += self.cfg.domain_rand.gravity_bias_range["z"][0]
        
        return return_

    def _update_command_by_terrain_goal(self):
        """
        根据地形中的目标点计算并更新机器人的运动指令。

        此函数仅在地形为 BarrierTrack 时有效。它执行以下操作：
        1. 从地形获取当前的目标位置。
        2. 将全局目标位置转换为机器人本地坐标系。
        3. 根据本地目标位置计算前向速度 (x)、侧向速度 (y) 和转向角速度 (yaw) 指令。
        4. 对计算出的指令进行裁剪和阈值处理。
        5. （可选）根据机器人正在交互的障碍物类型，调整速度指令。
        6. （可选）当机器人朝向与目标方向偏差过大时，停止前进。
        7. 更新 self.commands 张量。

        Raises:
            NotImplementedError: 如果地形不是 BarrierTrack 类型。
        """
        # 检查地形是否为 BarrierTrack 类型
        if self.check_BarrierTrack_terrain():
            # 获取全局坐标系下的当前目标点
            self.current_goal_global = self.terrain.get_goal_position(self.root_states[:, :3])
            
            # 将全局目标点转换到机器人本地坐标系
            current_goal_local = tf_apply(
                *tf_inverse(self.base_quat, self.root_states[:, :3]),
                self.current_goal_global,
            )
            
            # 计算指向本地目标的偏航角
            current_goal_yaw = torch.atan2(current_goal_local[:, 1], current_goal_local[:, 0]) # 范围在 +- pi 之间
            
            # --- 计算速度指令 --- #
            # 根据本地目标的 x 坐标计算前向速度指令
            x_cmd = torch.clip(
                current_goal_local[:, 0] * (1 if getattr(self.cfg.commands.goal_based, "x_ratio", None) is None else self.cfg.commands.goal_based.x_ratio),
                min= self.cfg.commands.ranges.lin_vel_x[0],
                max= self.cfg.commands.ranges.lin_vel_x[1],
            )
            # 如果启用，将低于阈值的小指令置零，以防止抖动
            if getattr(self.cfg.commands.goal_based, "follow_cmd_cutoff", False):
                x_cmd[torch.abs(x_cmd) < self.cfg.commands.lin_cmd_cutoff] = 0.
            
            # 根据本地目标的 y 坐标计算侧向速度指令
            y_cmd = torch.clip(
                current_goal_local[:, 1] * self.cfg.commands.goal_based.y_ratio,
                min= self.cfg.commands.ranges.lin_vel_y[0],
                max= self.cfg.commands.ranges.lin_vel_y[1],
            )
            if getattr(self.cfg.commands.goal_based, "follow_cmd_cutoff", False):
                y_cmd[torch.abs(y_cmd) < self.cfg.commands.lin_cmd_cutoff] = 0.
            
            # 根据目标偏航角计算角速度指令
            yaw_cmd = torch.clip(
                current_goal_yaw * self.cfg.commands.goal_based.yaw_ratio,
                min= self.cfg.commands.ranges.ang_vel_yaw[0],
                max= self.cfg.commands.ranges.ang_vel_yaw[1],
            )
            if getattr(self.cfg.commands.goal_based, "follow_cmd_cutoff", False):
                yaw_cmd[torch.abs(yaw_cmd) < self.cfg.commands.ang_cmd_cutoff] = 0.

            # --- 更新最终指令 --- #
            # 如果配置了 x_ratio，则更新前向速度指令
            if getattr(self.cfg.commands.goal_based, "x_ratio", None) is not None:
                self.commands[:, 0] = x_cmd
            
            # （可选）根据交互的障碍物类型调整速度范围
            if getattr(self.cfg.commands, "conditioned_on_obstacle", False):
                engaging_block_types = self.terrain.get_engaging_block_types(self.root_states[:, :3])
                for obstacle_name in self.cfg.terrain.BarrierTrack_kwargs["options"]:
                    env_mask = engaging_block_types == self.terrain.track_options_id_dict[obstacle_name]
                    self.commands[env_mask, 0] = torch.clip(
                        self.commands[env_mask, 0],
                        *getattr(self.cfg.commands.obstacle_conditioned_ranges, "{}_x".format(obstacle_name), [-1.0, 1.0]),
                    )
            
            # 更新侧向和转向指令
            self.commands[:, 1] = y_cmd
            self.commands[:, 2] = yaw_cmd
            
            # （可选）当机器人朝向与目标方向偏差过大时，停止前进，优先转弯
            if hasattr(self.cfg.commands.goal_based, "x_stop_by_yaw_threshold"):
                x_stop_threshold = self.cfg.commands.goal_based.x_stop_by_yaw_threshold
                stop_mask = torch.abs(current_goal_yaw) > x_stop_threshold
                self.commands[stop_mask, 0] = 0.
                # 当机器人重新朝向目标时，恢复之前的采样速度
                self.commands[~stop_mask, 0] = self.sampled_x_cmd_buffer[~stop_mask]
            
            # 如果采样的前向指令为零（即“停止”指令），则将所有指令置零
            self.commands[self.sampled_x_cmd_buffer == 0] = 0.
        else:
            raise NotImplementedError("Only BarrierTrack terrain is supported for now.")

    def _get_proprioception_obs(self, privileged= False):
        obs_buf = super()._get_proprioception_obs(privileged= privileged)
        
        if getattr(self.cfg.domain_rand, "randomize_gravity_bias", False) and (not privileged):
            assert hasattr(self, "gravity_bias")
            proprioception_slice = get_obs_slice(self.obs_segments, "proprioception")
            obs_buf[:, proprioception_slice[0].start + 6: proprioception_slice[0].start + 9] += self.gravity_bias
        
        return obs_buf

    def _get_engaging_block_obs(self, privileged= False):
        """
        计算机器人与障碍物交互的观测信息。

        此函数仅在地形为 BarrierTrack 时有效。它会计算机器人当前正在交互或即将交互的
        障碍物的相关信息，包括距离、类型（独热编码）以及其他详细信息。

        Args:
            privileged (bool, optional): 是否返回特权信息。默认为 False。

        Returns:
            torch.Tensor: 包含机器人与障碍物交互信息的张量。
                          张量的维度为 (num_envs, 1 + max_track_options + obstacle_info_dim)，
                          依次包含：到障碍物的距离、障碍物类型的独热编码、障碍物的详细信息。

        Raises:
            NotImplementedError: 如果地形不是 BarrierTrack 类型。
        """
        # 检查地形是否为 BarrierTrack 类型，如果不是则抛出异常
        if not self.check_BarrierTrack_terrain():
            # This could be wrong, check BarrierTrack implementation to get the exact shape.
            raise NotImplementedError("Only BarrierTrack terrain is supported for now.")
        
        # 获取所有环境中机器人基座的位置 (x, y, z)
        base_positions = self.root_states[:, 0:3] # (n_envs, 3)
        
        # 刷新用于障碍物检测的体积采样点
        self.refresh_volume_sample_points()
        
        # 计算到交互障碍物的距离
        engaging_block_distance = self.terrain.get_engaging_block_distance(
            base_positions,
            self.volume_sample_points - base_positions.unsqueeze(-2), # (n_envs, n_points, 3)
        ) # (num_envs,)
        
        # 获取交互障碍物的类型
        engaging_block_types = self.terrain.get_engaging_block_types(
            base_positions,
            self.volume_sample_points - base_positions.unsqueeze(-2), # (n_envs, n_points, 3)
        ) # (num_envs,)
        
        # 为障碍物类型创建独热编码
        engaging_block_type_onehot = torch.zeros(
            (self.num_envs, self.terrain.max_track_options),
            device= self.sim_device,
            dtype= torch.float,
        )
        # 填充独热编码
        engaging_block_type_onehot.scatter_(1, engaging_block_types.unsqueeze(1), 1.)
        
        # 获取交互障碍物的详细信息
        engaging_block_info = self.terrain.get_engaging_block_info(
            base_positions,
            self.volume_sample_points - base_positions.unsqueeze(-2), # (n_envs, n_points, 3)
        ) # (num_envs, obstacle_info_dim)
        
        # 将距离、独热编码类型和详细信息拼接成最终的观测张量
        engaging_block_obs = torch.cat([
            engaging_block_distance.unsqueeze(-1),
            engaging_block_type_onehot,
            engaging_block_info,
        ], dim= -1) # (num_envs, 1 + (max_obstacle_types + 1) + obstacle_info_dim)
        
        return engaging_block_obs

    def _get_sidewall_distance_obs(self, privileged= False):
        """
        计算机器人到赛道侧墙的距离观测。

        此函数仅在地形为 BarrierTrack 时有效。它会计算机器人基座到
        左右两侧墙体的距离。

        Args:
            privileged (bool, optional): 是否返回特权信息。默认为 False。

        Returns:
            torch.Tensor: 一个形状为 (num_envs, 2) 的张量，分别表示每个环境中的
                          机器人到左侧和右侧墙体的距离。如果地形不是 BarrierTrack，
                          则返回一个零张量。
        """
        # 检查地形是否为 BarrierTrack 类型
        if not self.check_BarrierTrack_terrain():
            # 如果不是 BarrierTrack 地形，则返回零张量，表示没有侧墙距离信息
            return torch.zeros((self.num_envs, 2), device= self.sim_device)
        # 获取所有环境中机器人基座的位置 (x, y, z)
        base_positions = self.root_states[:, 0:3] # (n_envs, 3)
        # 调用地形对象的方法计算并返回到侧墙的距离
        return self.terrain.get_sidewall_distance(base_positions)

    def _write_engaging_block_noise(self, noise_vec):
        if not hasattr(self.cfg.noise.noise_scales, "engaging_block"):
            return
        noise_vec[:] = self.cfg.noise.noise_scales.engaging_block * self.cfg.noise.noise_level * self.obs_scales.engaging_block
    
    def _write_sidewall_distance_noise(self, noise_vec):
        if not hasattr(self.cfg.noise.noise_scales, "sidewall_distance"):
            return
        noise_vec[:] = self.cfg.noise.noise_scales.sidewall_distance * self.cfg.noise.noise_level * self.obs_scales.sidewall_distance

    ##### adds-on with building the environment #####
    def _create_envs(self):        
        return_ = super()._create_envs()
        
        if hasattr(self.cfg.asset, "front_hip_names"):
            front_hip_names = getattr(self.cfg.asset, "front_hip_names")
            self.front_hip_indices = torch.zeros(len(front_hip_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i, name in enumerate(front_hip_names):
                self.front_hip_indices[i] = self.dof_names.index(name)
        else:
            front_hip_names = []

        if hasattr(self.cfg.asset, "rear_hip_names"):
            rear_hip_names = getattr(self.cfg.asset, "rear_hip_names")
            self.rear_hip_indices = torch.zeros(len(rear_hip_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i, name in enumerate(rear_hip_names):
                self.rear_hip_indices[i] = self.dof_names.index(name)
        else:
            rear_hip_names = []

        hip_names = front_hip_names + rear_hip_names
        if len(hip_names) > 0:
            self.hip_indices = torch.zeros(len(hip_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i, name in enumerate(hip_names):
                self.hip_indices[i] = self.dof_names.index(name)
        
        return return_

    def _draw_volume_sample_points_vis(self):
        self.refresh_volume_sample_points()
        sphere_geom = gymutil.WireframeSphereGeometry(0.005, 4, 4, None, color=(0., 1., 0.))
        sphere_penetrate_geom = gymutil.WireframeSphereGeometry(0.005, 4, 4, None, color=(1., 0.1, 0.))
        if self.cfg.terrain.selected == "BarrierTrack":
            penetration_mask = self.terrain.get_penetration_mask(self.volume_sample_points.view(-1, 3)).view(self.num_envs, -1)
        for env_idx in range(self.num_envs):
            for point_idx in range(self.volume_sample_points.shape[1]):
                sphere_pose = gymapi.Transform(gymapi.Vec3(*self.volume_sample_points[env_idx, point_idx]), r= None)
                if penetration_mask[env_idx, point_idx]:
                    gymutil.draw_lines(sphere_penetrate_geom, self.gym, self.viewer, self.envs[env_idx], sphere_pose)
                else:
                    gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[env_idx], sphere_pose)

    def _draw_goal_position_vis(self):
        sphere_geom = gymutil.WireframeSphereGeometry(0.1, 32, 32, None, color=(0., 0.1, 1.))
        for env_idx in range(self.num_envs):
            sphere_pose = gymapi.Transform(gymapi.Vec3(*self.current_goal_global[env_idx]), r= None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[env_idx], sphere_pose)

    def _draw_stepping_points_vis(self):
        """ draw stepping points based on self._reward_stepping_points """
        feet_pos, _ = self._get_target_pos_vel(
            self.feet_indices,
            self.feet_point_offsets,
            domain= gymapi.DOMAIN_ENV,
        )
        stepping_points = self.terrain.get_stepping_points(feet_pos.view(-1, 3)).view(self.num_envs, -1, 3)
        sphere_geom = gymutil.WireframeSphereGeometry(0.1, 8, 8, None, color=(0, 0.1, 1))
        for point in stepping_points.view(-1, 3):
            if not torch.isnan(point).any():
                sphere_pose = gymapi.Transform(gymapi.Vec3(*point), r= None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[0], sphere_pose)

    def _draw_debug_vis(self):
        return_ = super()._draw_debug_vis()

        if self.cfg.terrain.selected == "BarrierTrack":
            self.terrain.draw_virtual_terrain(self.viewer)
        if getattr(self.cfg.viewer, "draw_goal_position", False):
            self._draw_goal_position_vis()
        if getattr(self.cfg.viewer, "draw_stepping_points", False):
            self._draw_stepping_points_vis()
        
        return return_

    ##### defines observation segments, which tells the order of the entire flattened obs #####
    def get_obs_segment_from_components(self, components):
        """ Observation segment is defined as a list of lists/ints defining the tensor shape with
        corresponding order.
        """
        segments = super().get_obs_segment_from_components(components)
    
        if "engaging_block" in components:
            if not self.check_BarrierTrack_terrain():
                # This could be wrong, please check the implementation of BarrierTrack
                raise NotImplementedError("Only BarrierTrack terrain is supported for now.")
            else:
                segments["engaging_block"] = \
                    (1 + self.terrain.max_track_options + self.terrain.block_info_dim,)
        if "sidewall_distance" in components:
            self.check_BarrierTrack_terrain()
            segments["sidewall_distance"] = (2,)
        
        return segments

    ##### Additional rewards #####
    def _reward_world_vel_l2norm(self):
        return torch.norm((self.commands[:, :2] - self.root_states[:, 7:9]), dim= 1)

    def _reward_tracking_world_vel(self):
        world_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.root_states[:, 7:9]), dim= 1)
        return torch.exp(-world_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_lin_cmd(self):
        """ This reward term does not depend on the policy, depends on the command """
        return torch.norm(self.commands[:, :2], dim= 1)

    def _reward_lin_vel_x(self):
        return self.root_states[:, 7]
    
    def _reward_lin_vel_y_abs(self):
        return torch.abs(self.root_states[:, 8])
    
    def _reward_lin_vel_y_square(self):
        return torch.square(self.root_states[:, 8])

    def _reward_lin_pos_y(self):
        return torch.abs((self.root_states[:, :3] - self.env_origins)[:, 1])
    
    def _reward_yaw_abs(self):
        """ Aiming for the robot yaw to be zero (pointing to the positive x-axis) """
        yaw = get_euler_xyz(self.root_states[:, 3:7])[2]
        yaw[yaw > np.pi] -= np.pi * 2 # to range (-pi, pi)
        yaw[yaw < -np.pi] += np.pi * 2 # to range (-pi, pi)
        return torch.abs(yaw)

    def _reward_penetrate_depth(self):
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        penetration_depths = self.terrain.get_penetration_depths(self.volume_sample_points.view(-1, 3)).view(self.num_envs, -1)
        penetration_depths *= torch.norm(self.volume_sample_points_vel, dim= -1) + 1e-3
        return torch.sum(penetration_depths, dim= -1)

    def _reward_penetrate_volume(self):
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        penetration_mask = self.terrain.get_penetration_mask(self.volume_sample_points.view(-1, 3)).view(self.num_envs, -1)
        penetration_mask *= torch.norm(self.volume_sample_points_vel, dim= -1) + 1e-3
        return torch.sum(penetration_mask, dim= -1)

    def _reward_tilt_cond(self):
        """ Conditioned reward term in terms of whether the robot is engaging the tilt obstacle
        Use positive factor to enable rolling angle when incountering tilt obstacle
        """
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        roll, pitch, yaw = get_euler_xyz(self.root_states[:, 3:7])
        pi = torch.acos(torch.zeros(1)).item() * 2 # which is 3.1415927410125732
        roll[roll > pi] -= pi * 2 # to range (-pi, pi)
        roll[roll < -pi] += pi * 2 # to range (-pi, pi)
        if hasattr(self, "volume_sample_points"):
            self.refresh_volume_sample_points()
            stepping_obstacle_info = self.terrain.get_stepping_obstacle_info(self.volume_sample_points.view(-1, 3))
        else:
            stepping_obstacle_info = self.terrain.get_stepping_obstacle_info(self.root_states[:, :3])
        stepping_obstacle_info = stepping_obstacle_info.view(self.num_envs, -1, stepping_obstacle_info.shape[-1])
        # Assuming that each robot will only be in one obstacle or non obstacle.
        robot_stepping_obstacle_id = torch.max(stepping_obstacle_info[:, :, 0], dim= -1)[0]
        tilting_mask = robot_stepping_obstacle_id == self.terrain.track_options_id_dict["tilt"]
        return_ = torch.where(tilting_mask, torch.clip(torch.abs(roll), 0, torch.pi/2), -torch.clip(torch.abs(roll), 0, torch.pi/2))
        return return_

    def _reward_hip_pos(self):
        return torch.sum(torch.square(self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]), dim=1)

    def _reward_front_hip_pos(self):
        """ Reward the robot to stop moving its front hips """
        return torch.sum(torch.square(self.dof_pos[:, self.front_hip_indices] - self.default_dof_pos[:, self.front_hip_indices]), dim=1)

    def _reward_rear_hip_pos(self):
        """ Reward the robot to stop moving its rear hips """
        return torch.sum(torch.square(self.dof_pos[:, self.rear_hip_indices] - self.default_dof_pos[:, self.rear_hip_indices]), dim=1)
    
    def _reward_down_cond(self):
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_obstacle_info = self.terrain.get_engaging_block_info(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        roll, pitch, yaw = get_euler_xyz(self.root_states[:, 3:7])
        pi = torch.acos(torch.zeros(1)).item() * 2 # which is 3.1415927410125732
        pitch[pitch > pi] -= pi * 2 # to range (-pi, pi)
        pitch[pitch < -pi] += pi * 2 # to range (-pi, pi)
        engaging_mask = (engaging_obstacle_types == self.terrain.track_options_id_dict["down"]) \
            & (engaging_obstacle_info[:, -1] < 0.)
        pitch_err = torch.abs(pitch - 0.2)
        return torch.exp(-pitch_err/self.cfg.rewards.tracking_sigma) * engaging_mask # the higher positive factor, the more you want the robot to pitch down 0.2 rad

    def _reward_jump_x_vel_cond(self):
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_mask = (engaging_obstacle_types == self.terrain.track_options_id_dict["jump"])
        roll, pitch, yaw = get_euler_xyz(self.root_states[:, 3:7])
        pi = torch.acos(torch.zeros(1)).item() * 2 # which is 3.1415927410125732
        pitch[pitch > pi] -= pi * 2 # to range (-pi, pi)
        pitch[pitch < -pi] += pi * 2 # to range (-pi, pi)
        pitch_up_mask = pitch < -0.75 # a hack value

        return torch.clip(self.base_lin_vel[:, 0], max= 1.5) * engaging_mask * pitch_up_mask

    def _reward_sync_legs_cond(self):
        """ A hack to force same actuation on both rear legs when jump. """
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_mask = (engaging_obstacle_types == self.terrain.track_options_id_dict["jump"])
        rr_legs = torch.clone(self.actions[:, 6:9]) # shoulder, thigh, calf
        rl_legs = torch.clone(self.actions[:, 9:12]) # shoulder, thigh, calf
        rl_legs[:, 0] *= -1 # flip the sign of shoulder action
        return torch.norm(rr_legs - rl_legs, dim= -1) * engaging_mask
    
    def _reward_sync_all_legs_cond(self):
        """ A hack to force same actuation on both front/rear legs when jump. """
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_mask = (engaging_obstacle_types == self.terrain.track_options_id_dict["jump"])
        right_legs = torch.clone(torch.cat([
            self.actions[:, 0:3],
            self.actions[:, 6:9],
        ], dim= -1)) # shoulder, thigh, calf
        left_legs = torch.clone(torch.cat([
            self.actions[:, 3:6],
            self.actions[:, 9:12],
        ], dim= -1)) # shoulder, thigh, calf
        left_legs[:, 0] *= -1 # flip the sign of shoulder action
        left_legs[:, 3] *= -1 # flip the sign of shoulder action
        return torch.norm(right_legs - left_legs, p= 1, dim= -1) * engaging_mask
    
    def _reward_sync_all_legs(self):
        right_legs = torch.clone(torch.cat([
            self.actions[:, 0:3],
            self.actions[:, 6:9],
        ], dim= -1)) # shoulder, thigh, calf
        left_legs = torch.clone(torch.cat([
            self.actions[:, 3:6],
            self.actions[:, 9:12],
        ], dim= -1)) # shoulder, thigh, calf
        left_legs[:, 0] *= -1 # flip the sign of shoulder action
        left_legs[:, 3] *= -1 # flip the sign of shoulder action
        return torch.norm(right_legs - left_legs, p= 1, dim= -1)
    
    def _reward_dof_error_cond(self):
        """ Force dof error when not engaging obstacle """
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        not_engaging_mask = (engaging_obstacle_types == 0)
        return torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1) * not_engaging_mask
        
    def _reward_leap_bonous_cond(self):
        """ counteract the tracking reward loss during leap"""
        if not self.check_BarrierTrack_terrain(): return torch.zeros_like(self.root_states[:, 0])
        if not hasattr(self, "volume_sample_points"): return torch.zeros_like(self.root_states[:, 0])
        self.refresh_volume_sample_points()
        engaging_obstacle_distance = self.terrain.get_engaging_block_distance(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_obstacle_types = self.terrain.get_engaging_block_types(
            self.root_states[:, :3],
            self.volume_sample_points - self.root_states[:, :3].unsqueeze(-2), # (n_envs, n_points, 3)
        )
        engaging_mask = (engaging_obstacle_types == self.terrain.track_options_id_dict["leap"]) \
            & (engaging_obstacle_distance > 0.)

        world_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.root_states[:, 7:9]), dim= 1)
        return (1 - torch.exp(-world_vel_error/self.cfg.rewards.tracking_sigma)) * engaging_mask # reverse version of tracking reward

class LeggedRobotField(LeggedRobotFieldMixin, LeggedRobot):
    pass
