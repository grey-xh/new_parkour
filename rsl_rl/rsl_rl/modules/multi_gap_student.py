""" 多 Gap 时序记忆学生策略

策略在 EncoderStateAcRecurrent 骨架上叠加了以下增强模块：
  - Ego-motion 估计头：从本体感知历史预测 6 DoF 自运动
  - 接触/高度估计头：预测足端接触概率和机身高度
  - 视觉 Gap 检测头：从深度 latent 检测前方多个 Gap 几何
  - 视觉高度头：从深度预测教师 21x11 高度栅格残差
  - 可靠性门控头：评估当前视觉相对记忆的可信度
  - 地形融合编码：将 Gap 几何 + 本体上下文编码为 terrain latent

设计原则：
  - 数据集 GT 仅由算法侧消费，不进入本模块的前向观测路径
  - Actor 观测维度不变：增强模块输出替换原 depth_latent 槽位
  - 部署侧使用确定性规则保护，不使用 oracle-only 信息

Gap 几何格式：
  [near_x, near_y, far_x, far_y, width, depth, relative_heading]
  坐标系为当前 yaw 对齐的重力坐标系
"""

import copy
import math

import torch
import torch.nn.functional as F

from rsl_rl.modules.all_mixer import EncoderStateAcRecurrent
from rsl_rl.modules.encoder_actor_critic import EncoderActorCriticMixin
from rsl_rl.modules.mlp import MlpModel
from rsl_rl.modules.temporal_gap_observer import TemporalGapGeometryObserver
from rsl_rl.utils.collections import namedarraytuple
from rsl_rl.utils.utils import get_obs_slice, get_subobs_by_components


# 多 Gap actor 隐藏状态：包含 base 循环状态 + Gap 时序记忆
MultiGapActorHiddenState = namedarraytuple("MultiGapActorHiddenState", [
    "base",                  # 基础循环网络隐藏状态
    "gap_geometry",          # 持久 Gap 几何 [batch, slots, 7]
    "gap_confidence",        # 持久 Gap 置信度 [batch, slots]
    "previous_depth_latent", # 上一帧深度 latent（用于 stale-safe 检测）
    "height_residual",       # 教师高度栅格残差 [batch, 21*11]
    "height_memory_valid",   # 高度记忆是否已写入 [batch, 1]
    "temporal_depth_history",# flattened Gap2 observer depth window
    "temporal_proprio_history",# flattened Gap2 observer proprio window
    "temporal_history_valid",# flattened Gap2 observer validity window
    "dynamics_history",      # independent deployable dynamics-GRU state
])


class MultiGapStudentPolicy(EncoderStateAcRecurrent):
    """多 Gap 学生策略：在循环编码-动作-循环基座上叠加时序地形记忆模块

    各增强模块的输入/输出/监督信号：
      - ego_motion_head: proprio latent → [dx,dy,dz,droll,dpitch,dyaw, logvar×6]
        监督：GT ego motion（仿真里程计差值），部署侧不可用
      - contact_state_head: proprio latent → [0,1]^4 足端接触概率
        监督：GT 接触标签
      - base_height_head: proprio latent → 机身高度（softplus 保证非负）
        监督：GT base_height
      - visual_gap_head: depth latent → [near_x,near_y,far_x,far_y,width,depth,heading,conf]×slots
        监督：GT Gap 几何（仅新帧写入时生效）
      - visual_height_head: depth latent → 21×11 教师高度栅格残差
        监督：GT height_measurements - baseline
      - reliability_gate: 视觉+记忆+本体上下文 → [0,1] 门控权重
        监督：基于视觉绝对误差构造的连续可靠性目标

    关键设计约束：
      - 所有监督信号来自仿真 GT，不进入 actor 前向观测
      - actor 输入维度与单 Gap 学生完全相同：proprioception + terrain_latent
      - 部署侧使用确定性规则（depth_change_threshold）替代 learned depth_is_new
    """

    def __init__(
        self,
        *args,
        # --- Gap 记忆槽位配置 ---
        max_gap_slots=3,               # 持久 Gap 记忆槽位数（3 条）
        max_course_gaps=None,          # 课程级 Gap 总数上限，默认等于 max_gap_slots
        gap_feature_dim=7,             # 每条 Gap 特征维度 [near_x,near_y,far_x,far_y,width,depth,heading]
        multi_gap_head_hidden_sizes=(128, 64),  # 多 Gap 检测头 MLP 隐藏层
        gate_hidden_sizes=(128, 64),   # 可靠性门控头 MLP 隐藏层
        # --- 置信度衰减 ---
        memory_confidence_decay=0.98,  # 每控制步置信度衰减系数
        memory_valid_threshold=0.05,   # 置信度低于此阈值视为无效
        # --- 解析地形桥 ---
        use_analytic_height_bridge=False,      # 使用解析桥（Gap 几何→教师 height latent）
        use_analytic_terrain_residual=False,   # 在解析桥基础上增加深度残差校正
        height_measurement_points_x=None,      # 教师高度栅格 X 坐标（-0.5~1.5m, 21 点）
        height_measurement_points_y=None,      # 教师高度栅格 Y 坐标（-0.5~0.5m, 11 点）
        height_measurements_offset=-0.2,       # 高度栅格化偏移
        height_measurements_scale=5.0,         # 高度栅格化缩放
        # --- Ego-motion 模式 ---
        use_kinematic_ego_motion=False,        # 使用运动学积分（需 estimated_state）
        kinematic_ego_motion_forward_scale=1.0,
        use_command_ego_motion=False,          # 使用命令积分（v_cmd * dt）
        learned_ego_motion_forward_scale=1.0,  # 学习式 ego-motion 前向缩放校准系数
        control_dt=0.02,                       # 控制步长（50 Hz）
        use_temporal_camera_motion_compensation=False,
        camera_motion_history_steps=12,
        ang_vel_obs_scale=0.25,                # 角速度观测缩放
        command_obs_scale_x=2.0,               # 线速度 x 观测缩放
        command_obs_scale_y=2.0,               # 线速度 y 观测缩放
        # --- 帧对齐与 stale-safe 保护 ---
        visual_gap_frame_age=0.0,              # 视觉 Gap 检测的采集年龄补偿（秒）
        visual_height_frame_age=0.0,           # 视觉高度的采集年龄补偿（秒）
        visual_gap_write_min_near_x=0.2,       # 视觉 Gap 写入最小近沿距离（m）
        visual_gap_write_max_near_x=1.6,       # 视觉 Gap 写入最大近沿距离（m）
        stale_safe_by_depth_change=False,      # 使用深度 latent 变化检测替代 learned depth_is_new
        depth_change_threshold=1.0e-6,         # 深度 latent 逐元素差异阈值
        analytic_gap_confidence_threshold=0.8, # 视觉 Gap 写入的最小置信度阈值
        # --- Gap 关联规则 ---
        gap_association_distance_threshold=0.55,   # 关联判断的最大边缘误差（m）
        gap_association_min_overlap=0.05,          # 最小重叠宽度（m）
        gap_new_object_min_platform=0.4,           # 新 Gap 与最远已知 Gap 的最小平台分离（m）
        gap_association_skip_min_platform=0.8,     # 可跳过较早课程槽位的最小平台分离（m）
        # --- 记忆更新策略 ---
        update_matched_gap_memory=True,         # 允许对已匹配 Gap 执行完整几何替换
        update_matched_gap_memory_when_dynamics_safe=False,
        matched_gap_geometry_update_gain=1.0,
        use_reliability_write_gate=False,
        reliability_write_gate_threshold=0.5,
        use_temporal_gap_reprojection=False,
        use_temporal_gap_geometry_observer=False,
        temporal_gap_history_steps=64,
        temporal_gap_proprio_feature_size=64,
        temporal_gap_hidden_size=128,
        temporal_gap_course_slots=1,
        temporal_gap_confidence_threshold=0.80,
        temporal_gap_longitudinal_offset=0.0,
        correct_matched_gap_translation=False,  # 允许对已匹配 Gap 执行纵向平移校正
        matched_gap_translation_max_innovation=0.2,  # 重锚定最大创新量（m）
        matched_gap_translation_gain=0.5,      # 重锚定增益（每次最多校正 50% 偏差）
        matched_gap_translation_max_abs_pitch=0.35,  # 重锚定最大 pitch 阈值（rad）
        matched_gap_translation_max_ang_vel=2.5,     # 重锚定最大角速度阈值（rad/s）
        matched_gap_translation_min_contact_feet=2,  # 重锚定最小接触足数
        matched_gap_translation_hold_near_x=0.5,     # 近沿 < 此值时触发 hold
        # --- Gap 退役规则 ---
        gap_retire_far_x=-0.1,               # 首次退役远沿阈值（相对 base）
        gap_retire_after_first_far_x=-0.02,  # 后续退役远沿阈值（更宽松）
        gap_retire_max_abs_roll=0.5,         # 退役最大 abs roll（rad）
        gap_retire_max_abs_pitch=0.65,       # 退役最大 abs pitch（rad）
        gap_retire_max_ang_vel=2.0,          # 退役最大角速度（rad/s）
        gap_retire_max_contact_feet=1,       # 退役最大接触足数
        hold_final_gap_until_reset=False,    # 最终 Gap 在 episode reset 前保持
        confirm_new_gap_with_two_frames=False,  # 新 Gap 需两帧确认
        single_frame_confirm_confidence=None,
        # --- 视觉高度桥 ---
        use_visual_height_bridge=False,
        visual_height_confidence_threshold=0.3,
        use_spatial_visual_height_bridge=False,
        use_spatial_visual_height_row_bridge=False,
        use_spatial_visual_gap_interval_bridge=False,
        use_spatial_visual_gap_multi_interval_bridge=False,
        visual_gap_interval_near_offset=0.0,
        visual_gap_interval_width_offset=0.0,
        visual_gap_interval_min_width=None,
        visual_gap_interval_max_width=None,
        visual_gap_interval_memory_min_width=None,
        visual_height_min_row_run=1,
        visual_height_write_min_x=-0.5,
        visual_height_near_dilation_rows=0,
        use_height_profile_gap_objects=False,
        use_regular_gap_prior=False,
        regular_gap_spacing=1.0,
        regular_gap_width=0.55,
        regular_gap_first_near=None,
        regular_gap_depth=0.6,
        regular_gap_prior_confidence=0.25,
        use_visual_height_profile_bridge=False,
        use_spatial_visual_height_profile_bridge=False,
        use_spatial_visual_gap_head=False,
        bounded_spatial_gap_head=False,
        use_dedicated_visual_gap_observer=False,
        # --- 无损 belief residual 接口 ---
        use_belief_residual_adapter=False,
        belief_adapter_hidden_size=64,
        belief_fusion_alpha=0.0,
        belief_target_course_index=None,
        belief_residual_near_x_cutoff=None,
        belief_residual_near_x_temperature=0.1,
        gap1_phase_adapter_hidden_size=64,
        gap1_phase_adapter_alpha=0.0,
        gap1_phase_residual_scale=0.05,
        gap1_phase_near_x_start=1.10,
        gap1_phase_far_x_end=-0.15,
        gap1_phase_gate_temperature=0.10,
        # --- 本体历史动力学 belief ---
        use_dynamics_belief_adapter=False,
        dynamics_belief_dim=17,
        dynamics_belief_hidden_size=64,
        dynamics_fusion_alpha=0.0,
        dynamics_residual_scale=0.05,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if len(self.encoder_component_names) != 1 or self.encoder_component_names[0] != "forward_depth":
            raise ValueError(
                "MultiGapStudentPolicy currently requires one forward_depth encoder"
            )
        if gap_feature_dim != 7:
            raise ValueError("The current propagation model requires gap_feature_dim=7")

        self.max_gap_slots = int(max_gap_slots)
        self.max_course_gaps = (
            self.max_gap_slots
            if max_course_gaps is None else int(max_course_gaps)
        )
        if not 1 <= self.max_course_gaps <= self.max_gap_slots:
            raise ValueError(
                "max_course_gaps must be in [1, max_gap_slots]"
            )
        self.gap_feature_dim = int(gap_feature_dim)
        self.memory_confidence_decay = float(memory_confidence_decay)
        self.memory_valid_threshold = float(memory_valid_threshold)
        self.use_analytic_height_bridge = bool(use_analytic_height_bridge)
        self.use_analytic_terrain_residual = bool(
            use_analytic_terrain_residual
        )
        self.use_kinematic_ego_motion = bool(use_kinematic_ego_motion)
        self.kinematic_ego_motion_forward_scale = float(
            kinematic_ego_motion_forward_scale
        )
        if self.kinematic_ego_motion_forward_scale <= 0.0:
            raise ValueError(
                "kinematic_ego_motion_forward_scale must be positive"
            )
        self.use_command_ego_motion = bool(use_command_ego_motion)
        self.learned_ego_motion_forward_scale = float(
            learned_ego_motion_forward_scale
        )
        if self.learned_ego_motion_forward_scale <= 0.0:
            raise ValueError(
                "learned_ego_motion_forward_scale must be positive"
            )
        if self.use_kinematic_ego_motion and self.use_command_ego_motion:
            raise ValueError(
                "use_kinematic_ego_motion and use_command_ego_motion are "
                "mutually exclusive"
            )
        self.control_dt = float(control_dt)
        self.use_temporal_camera_motion_compensation = bool(
            use_temporal_camera_motion_compensation
        )
        self.camera_motion_history_steps = int(camera_motion_history_steps)
        if self.camera_motion_history_steps < 1:
            raise ValueError("camera_motion_history_steps must be positive")
        self.ang_vel_obs_scale = float(ang_vel_obs_scale)
        self.command_obs_scale_x = float(command_obs_scale_x)
        self.command_obs_scale_y = float(command_obs_scale_y)
        self.visual_gap_frame_age = float(visual_gap_frame_age)
        self.visual_height_frame_age = float(visual_height_frame_age)
        self.visual_gap_write_min_near_x = float(
            visual_gap_write_min_near_x
        )
        self.visual_gap_write_max_near_x = float(
            visual_gap_write_max_near_x
        )
        self.stale_safe_by_depth_change = bool(stale_safe_by_depth_change)
        self.depth_change_threshold = float(depth_change_threshold)
        self.analytic_gap_confidence_threshold = float(
            analytic_gap_confidence_threshold
        )
        self.gap_association_distance_threshold = float(
            gap_association_distance_threshold
        )
        self.gap_association_min_overlap = float(
            gap_association_min_overlap
        )
        self.gap_new_object_min_platform = float(
            gap_new_object_min_platform
        )
        self.gap_association_skip_min_platform = float(
            gap_association_skip_min_platform
        )
        self.update_matched_gap_memory = bool(update_matched_gap_memory)
        self.update_matched_gap_memory_when_dynamics_safe = bool(
            update_matched_gap_memory_when_dynamics_safe
        )
        self.matched_gap_geometry_update_gain = float(
            matched_gap_geometry_update_gain
        )
        if not 0.0 < self.matched_gap_geometry_update_gain <= 1.0:
            raise ValueError(
                "matched_gap_geometry_update_gain must be in (0, 1]"
            )
        self.use_reliability_write_gate = bool(use_reliability_write_gate)
        self.reliability_write_gate_threshold = float(
            reliability_write_gate_threshold
        )
        if not 0.0 < self.reliability_write_gate_threshold < 1.0:
            raise ValueError(
                "reliability_write_gate_threshold must be in (0, 1)"
            )
        self.use_temporal_gap_reprojection = bool(
            use_temporal_gap_reprojection
        )
        self.use_temporal_gap_geometry_observer = bool(
            use_temporal_gap_geometry_observer
        )
        self.temporal_gap_history_steps = int(temporal_gap_history_steps)
        if self.temporal_gap_history_steps < 2:
            raise ValueError("temporal_gap_history_steps must be at least 2")
        self.temporal_gap_course_slots = int(temporal_gap_course_slots)
        if not 1 <= self.temporal_gap_course_slots <= self.max_gap_slots:
            raise ValueError(
                "temporal_gap_course_slots must be in [1, max_gap_slots]"
            )
        self.temporal_gap_confidence_threshold = float(
            temporal_gap_confidence_threshold
        )
        self.temporal_gap_longitudinal_offset = float(
            temporal_gap_longitudinal_offset
        )
        if not 0.0 < self.temporal_gap_confidence_threshold < 1.0:
            raise ValueError(
                "temporal_gap_confidence_threshold must be in (0, 1)"
            )
        self.correct_matched_gap_translation = bool(
            correct_matched_gap_translation
        )
        self.matched_gap_translation_max_innovation = float(
            matched_gap_translation_max_innovation
        )
        self.matched_gap_translation_gain = float(
            matched_gap_translation_gain
        )
        self.matched_gap_translation_max_abs_pitch = float(
            matched_gap_translation_max_abs_pitch
        )
        self.matched_gap_translation_max_ang_vel = float(
            matched_gap_translation_max_ang_vel
        )
        self.matched_gap_translation_min_contact_feet = int(
            matched_gap_translation_min_contact_feet
        )
        self.matched_gap_translation_hold_near_x = float(
            matched_gap_translation_hold_near_x
        )
        self.gap_retire_far_x = float(gap_retire_far_x)
        self.gap_retire_after_first_far_x = float(
            gap_retire_after_first_far_x
        )
        self.gap_retire_max_abs_roll = float(gap_retire_max_abs_roll)
        self.gap_retire_max_abs_pitch = float(gap_retire_max_abs_pitch)
        self.gap_retire_max_ang_vel = float(gap_retire_max_ang_vel)
        self.gap_retire_max_contact_feet = int(
            gap_retire_max_contact_feet
        )
        self.hold_final_gap_until_reset = bool(hold_final_gap_until_reset)
        self.confirm_new_gap_with_two_frames = bool(
            confirm_new_gap_with_two_frames
        )
        self.single_frame_confirm_confidence = (
            None if single_frame_confirm_confidence is None
            else float(single_frame_confirm_confidence)
        )
        if (
            self.single_frame_confirm_confidence is not None
            and not 0.0 < self.single_frame_confirm_confidence < 1.0
        ):
            raise ValueError(
                "single_frame_confirm_confidence must be in (0, 1)"
            )
        if not 0.0 < self.matched_gap_translation_gain <= 1.0:
            raise ValueError("matched_gap_translation_gain must be in (0, 1]")
        if self.matched_gap_translation_max_innovation <= 0.0:
            raise ValueError(
                "matched_gap_translation_max_innovation must be positive"
            )
        if not 0 <= self.matched_gap_translation_min_contact_feet <= 4:
            raise ValueError(
                "matched_gap_translation_min_contact_feet must be in [0, 4]"
            )
        if self.gap_retire_max_abs_roll <= 0.0:
            raise ValueError("gap_retire_max_abs_roll must be positive")
        if self.gap_retire_max_abs_pitch <= 0.0:
            raise ValueError("gap_retire_max_abs_pitch must be positive")
        if self.gap_retire_max_ang_vel <= 0.0:
            raise ValueError("gap_retire_max_ang_vel must be positive")
        if not 0 <= self.gap_retire_max_contact_feet <= 4:
            raise ValueError(
                "gap_retire_max_contact_feet must be in [0, 4]"
            )
        self.use_visual_height_bridge = bool(use_visual_height_bridge)
        self.visual_height_confidence_threshold = float(
            visual_height_confidence_threshold
        )
        self.use_spatial_visual_height_bridge = bool(
            use_spatial_visual_height_bridge
        )
        self.use_spatial_visual_height_row_bridge = bool(
            use_spatial_visual_height_row_bridge
        )
        self.use_spatial_visual_gap_interval_bridge = bool(
            use_spatial_visual_gap_interval_bridge
        )
        self.use_spatial_visual_gap_multi_interval_bridge = bool(
            use_spatial_visual_gap_multi_interval_bridge
        )
        self.visual_gap_interval_near_offset = float(
            visual_gap_interval_near_offset
        )
        self.visual_gap_interval_width_offset = float(
            visual_gap_interval_width_offset
        )
        self.visual_gap_interval_min_width = (
            None if visual_gap_interval_min_width is None
            else float(visual_gap_interval_min_width)
        )
        self.visual_gap_interval_max_width = (
            None if visual_gap_interval_max_width is None
            else float(visual_gap_interval_max_width)
        )
        self.visual_gap_interval_memory_min_width = (
            None if visual_gap_interval_memory_min_width is None
            else float(visual_gap_interval_memory_min_width)
        )
        if (
            self.visual_gap_interval_min_width is not None
            and self.visual_gap_interval_max_width is not None
            and self.visual_gap_interval_max_width
            < self.visual_gap_interval_min_width
        ):
            raise ValueError(
                "visual_gap_interval_max_width must be >= min_width"
            )
        if (
            self.visual_gap_interval_memory_min_width is not None
            and self.visual_gap_interval_memory_min_width <= 0.0
        ):
            raise ValueError(
                "visual_gap_interval_memory_min_width must be positive"
            )
        self.visual_height_min_row_run = int(visual_height_min_row_run)
        if self.visual_height_min_row_run not in (1, 2):
            raise ValueError("visual_height_min_row_run must be 1 or 2")
        self.visual_height_write_min_x = float(visual_height_write_min_x)
        self.visual_height_near_dilation_rows = int(
            visual_height_near_dilation_rows
        )
        if not 0 <= self.visual_height_near_dilation_rows <= 3:
            raise ValueError(
                "visual_height_near_dilation_rows must be in [0, 3]"
            )
        self.use_height_profile_gap_objects = bool(
            use_height_profile_gap_objects
        )
        self.use_regular_gap_prior = bool(use_regular_gap_prior)
        self.regular_gap_spacing = float(regular_gap_spacing)
        self.regular_gap_width = float(regular_gap_width)
        self.regular_gap_first_near = (
            None if regular_gap_first_near is None
            else float(regular_gap_first_near)
        )
        self.regular_gap_depth = float(regular_gap_depth)
        self.regular_gap_prior_confidence = float(
            regular_gap_prior_confidence
        )
        if not 0.0 < self.regular_gap_prior_confidence < 1.0:
            raise ValueError("regular_gap_prior_confidence must be in (0, 1)")
        self.use_visual_height_profile_bridge = bool(
            use_visual_height_profile_bridge
        )
        self.use_spatial_visual_height_profile_bridge = bool(
            use_spatial_visual_height_profile_bridge
        )
        self.use_spatial_visual_gap_head = bool(
            use_spatial_visual_gap_head
        )
        self.bounded_spatial_gap_head = bool(bounded_spatial_gap_head)
        self.use_dedicated_visual_gap_observer = bool(
            use_dedicated_visual_gap_observer
        )
        self._ang_vel_obs_slice = get_obs_slice(
            self.obs_segments, "ang_vel"
        )[0]
        self._gravity_obs_slice = get_obs_slice(
            self.obs_segments, "projected_gravity"
        )[0]
        self._commands_obs_slice = get_obs_slice(
            self.obs_segments, "commands"
        )[0]
        depth_latent_size = int(self.encoder_output_size)
        estimator_latent_size = int(self.memory_s.rnn.hidden_size)

        self.ego_motion_head = MlpModel(
            estimator_latent_size,
            list(multi_gap_head_hidden_sizes),
            output_size=12,  # 6DoF mean and six log-variances
            nonlinearity="ELU",
        )
        self.contact_state_head = MlpModel(
            estimator_latent_size,
            list(multi_gap_head_hidden_sizes),
            output_size=4,
            nonlinearity="ELU",
        )
        self.base_height_head = MlpModel(
            estimator_latent_size,
            list(multi_gap_head_hidden_sizes),
            output_size=1,
            nonlinearity="ELU",
        )
        self.visual_gap_head = MlpModel(
            depth_latent_size,
            list(multi_gap_head_hidden_sizes),
            output_size=self.max_gap_slots * (self.gap_feature_dim + 1),
            nonlinearity="ELU",
        )
        self.visual_height_head = MlpModel(
            depth_latent_size,
            [128],
            output_size=21 * 11,
            nonlinearity="ELU",
        )
        self.visual_height_confidence_head = MlpModel(
            depth_latent_size,
            [128],
            output_size=21 * 11,
            nonlinearity="ELU",
        )
        # A missing/untrained camera frame must mean flat terrain, not an
        # arbitrary spatial pattern.  The head predicts only the terrain
        # depression relative to the current base-height-dependent baseline.
        # Supervision keeps this residual non-negative; leaving the output
        # linear preserves useful gradients from the exact zero initialization.
        torch.nn.init.zeros_(self.visual_height_head.model[-1].weight)
        torch.nn.init.zeros_(self.visual_height_head.model[-1].bias)
        torch.nn.init.zeros_(self.visual_height_confidence_head.model[-1].weight)
        torch.nn.init.constant_(
            self.visual_height_confidence_head.model[-1].bias, -5.0
        )
        conv_layers = [
            module for module in self.encoders[0].conv.modules()
            if isinstance(module, torch.nn.Conv2d)
        ]
        if not conv_layers:
            raise ValueError("The depth encoder has no spatial Conv2d features")
        spatial_channels = conv_layers[-1].out_channels
        spatial_height, spatial_width = self.encoders[0].conv.conv_out_resolution(
            48, 64
        )
        spatial_feature_size = spatial_channels * spatial_height * spatial_width
        if self.use_spatial_visual_height_bridge and spatial_width != 11:
            raise ValueError(
                "Spatial height bridge expects 11 lateral feature columns, "
                f"got {spatial_width}"
            )
        self.visual_height_spatial_head = torch.nn.Conv2d(
            spatial_channels, 2, kernel_size=1
        )
        self.visual_height_spatial_raster_head = torch.nn.Sequential(
            torch.nn.Upsample(
                size=(21, 11), mode="bilinear", align_corners=True
            ),
            torch.nn.Conv2d(
                spatial_channels, spatial_channels, kernel_size=3, padding=1
            ),
            torch.nn.ELU(),
            torch.nn.Conv2d(spatial_channels, 2, kernel_size=1),
        )
        torch.nn.init.zeros_(self.visual_height_spatial_raster_head[-1].weight)
        torch.nn.init.zeros_(self.visual_height_spatial_raster_head[-1].bias)
        # 0.27 initial confidence is conservative but still supplies useful
        # gradients under balanced BCE. The former -5 initialization trapped
        # the detector in an all-negative solution for hundreds of updates.
        self.visual_height_spatial_raster_head[-1].bias.data[0] = -1.0
        self.visual_height_spatial_row_head = MlpModel(
            spatial_channels * spatial_height,
            [128, 64],
            output_size=2 * 21,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.visual_height_spatial_row_head.model[-1].weight)
        torch.nn.init.zeros_(self.visual_height_spatial_row_head.model[-1].bias)
        self.visual_height_spatial_row_head.model[-1].bias.data[:21] = -1.0
        # Structured single-object detector: presence, near edge, width and
        # depth.  Unlike 21 independent row classifications this cannot emit
        # disconnected false components, and it exposes the two timing-critical
        # edges as direct regression targets.
        self.visual_gap_interval_head = MlpModel(
            spatial_channels * spatial_height,
            [128, 64],
            output_size=4,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.visual_gap_interval_head.model[-1].weight)
        torch.nn.init.zeros_(self.visual_gap_interval_head.model[-1].bias)
        self.visual_gap_interval_head.model[-1].bias.data[0] = -2.0
        self.visual_gap_multi_interval_head = MlpModel(
            spatial_channels * spatial_height,
            [128, 64],
            output_size=self.max_gap_slots * 4,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(
            self.visual_gap_multi_interval_head.model[-1].weight
        )
        torch.nn.init.zeros_(
            self.visual_gap_multi_interval_head.model[-1].bias
        )
        self.visual_gap_multi_interval_head.model[-1].bias.data[0::4] = -2.0
        self.visual_height_vertical_decoder = torch.nn.Linear(
            spatial_height, 21
        )
        self.visual_height_profile_head = MlpModel(
            depth_latent_size,
            [128],
            output_size=2 * 21,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.visual_height_profile_head.model[-1].weight)
        torch.nn.init.zeros_(self.visual_height_profile_head.model[-1].bias)
        self.visual_height_profile_head.model[-1].bias.data[:21] = -5.0
        self.visual_height_spatial_profile_head = MlpModel(
            spatial_feature_size,
            [256, 128],
            output_size=2 * 21,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(
            self.visual_height_spatial_profile_head.model[-1].weight
        )
        torch.nn.init.zeros_(
            self.visual_height_spatial_profile_head.model[-1].bias
        )
        self.visual_height_spatial_profile_head.model[-1].bias.data[:21] = -5.0
        self.visual_gap_spatial_head = MlpModel(
            spatial_feature_size,
            [256, 128],
            output_size=self.max_gap_slots * (self.gap_feature_dim + 1),
            nonlinearity="ELU",
        )
        with torch.no_grad():
            self.visual_gap_spatial_head.model[-1].bias[
                self.gap_feature_dim::self.gap_feature_dim + 1
            ] = -4.0
        if self.use_dedicated_visual_gap_observer:
            # A control-independent depth branch may be trained without
            # changing model_25000's encoder. Three strided convolutions retain
            # the image-space location needed for accurate range regression.
            self.dedicated_visual_gap_observer = torch.nn.Sequential(
                torch.nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
                torch.nn.ELU(),
                torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                torch.nn.ELU(),
                torch.nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                torch.nn.ELU(),
                torch.nn.Flatten(),
                torch.nn.Linear(64 * 6 * 8, 256),
                torch.nn.ELU(),
                torch.nn.Linear(
                    256, self.max_gap_slots * (self.gap_feature_dim + 1)
                ),
            )
            with torch.no_grad():
                self.dedicated_visual_gap_observer[-1].bias[
                    self.gap_feature_dim::self.gap_feature_dim + 1
                ] = -2.0
        if (
            self.use_temporal_gap_geometry_observer
            and not self.use_dedicated_visual_gap_observer
        ):
            raise ValueError(
                "temporal Gap geometry observer requires the dedicated "
                "2-D depth observer"
            )
        # The dedicated observer's penultimate representation is a frozen,
        # spatially rich encoding of each delivered 48x64 depth frame.  The
        # temporal head is deliberately separate so it can be supervised
        # without changing model_25000 or the established single-frame head.
        if self.use_dedicated_visual_gap_observer:
            depth_feature_size = self.dedicated_visual_gap_observer[-1].in_features
            self.temporal_gap_geometry_observer = TemporalGapGeometryObserver(
                depth_feature_size=depth_feature_size,
                # ``memory_s`` is the frozen recurrent encoding of the normal
                # proprioceptive history, not a simulator state or oracle.
                proprio_size=estimator_latent_size,
                proprio_feature_size=temporal_gap_proprio_feature_size,
                hidden_size=temporal_gap_hidden_size,
                num_gap_slots=self.temporal_gap_course_slots,
                longitudinal_offset=self.temporal_gap_longitudinal_offset,
            )
        torch.nn.init.zeros_(self.visual_height_spatial_head.weight)
        torch.nn.init.zeros_(self.visual_height_spatial_head.bias)
        self.visual_height_spatial_head.bias.data[0] = -5.0
        with torch.no_grad():
            interpolation_basis = torch.eye(spatial_height).reshape(
                spatial_height, 1, spatial_height
            )
            interpolation_weights = F.interpolate(
                interpolation_basis,
                size=21,
                mode="linear",
                align_corners=True,
            ).squeeze(1).transpose(0, 1)
            self.visual_height_vertical_decoder.weight.copy_(
                interpolation_weights
            )
            self.visual_height_vertical_decoder.bias.zero_()
        quality_input_size = depth_latent_size * 2 + estimator_latent_size
        self.depth_quality_head = MlpModel(
            quality_input_size,
            list(multi_gap_head_hidden_sizes),
            output_size=8,  # six quality values, is-new probability, frame age
            nonlinearity="ELU",
        )
        self.dynamic_gate_encoder = MlpModel(
            estimator_latent_size,
            [32],
            output_size=16,
            nonlinearity="ELU",
        )
        robot_state_context_size = 4 + 1 + 6
        gate_input_size = (
            2 * self.gap_feature_dim + 2 + 6 + 2 + 6 + 16
            + robot_state_context_size
        )
        self.reliability_gate = MlpModel(
            gate_input_size,
            list(gate_hidden_sizes),
            output_size=1,
            nonlinearity="ELU",
        )
        # Correct capture-time visual edges into the current yaw-aligned
        # frame using only deployable visual/memory/proprioceptive context.
        self.temporal_gap_reprojection_head = MlpModel(
            gate_input_size,
            list(gate_hidden_sizes),
            output_size=2,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.temporal_gap_reprojection_head.model[-1].weight)
        torch.nn.init.zeros_(self.temporal_gap_reprojection_head.model[-1].bias)
        terrain_input_size = (
            self.max_gap_slots * (self.gap_feature_dim + 2)
            + robot_state_context_size
        )
        self.fused_terrain_encoder = MlpModel(
            terrain_input_size,
            [128, 64],
            output_size=depth_latent_size,
            nonlinearity="ELU",
        )
        # Structured Gap geometry captures global take-off timing but omits
        # local landing-surface detail present in the teacher height map.  A
        # zero-initialized depth residual restores that information while the
        # structured temporal path remains the stable base representation.
        self.terrain_depth_residual = MlpModel(
            depth_latent_size * 2,
            [64],
            output_size=depth_latent_size,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.terrain_depth_residual.model[-1].weight)
        torch.nn.init.zeros_(self.terrain_depth_residual.model[-1].bias)
        self.terrain_detail_encoder = copy.deepcopy(self.encoders[0])
        detail_output_layer = next(
            module
            for module in reversed(list(self.terrain_detail_encoder.modules()))
            if isinstance(module, torch.nn.Linear)
        )
        torch.nn.init.zeros_(detail_output_layer.weight)
        torch.nn.init.zeros_(detail_output_layer.bias)

        # Preserve the proven teacher terrain coordinate system. Gap geometry
        # can reconstruct the teacher's fixed local height raster almost
        # exactly; the training entry point installs the teacher encoder
        # weights here and keeps them frozen.
        if height_measurement_points_x is None:
            height_measurement_points_x = [
                -0.5 + 0.1 * index for index in range(21)
            ]
        if height_measurement_points_y is None:
            height_measurement_points_y = [
                -0.5 + 0.1 * index for index in range(11)
            ]
        height_x = torch.as_tensor(height_measurement_points_x, dtype=torch.float32)
        height_y = torch.as_tensor(height_measurement_points_y, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(height_x, height_y, indexing="ij")
        self.register_buffer(
            "height_measurement_grid",
            torch.stack((grid_x.flatten(), grid_y.flatten()), dim=-1),
        )
        self.height_measurements_offset = float(height_measurements_offset)
        self.height_measurements_scale = float(height_measurements_scale)
        self.analytic_height_encoder = MlpModel(
            self.height_measurement_grid.shape[0],
            [128, 64, depth_latent_size],
            output_size=None,
            nonlinearity="CELU",
        )
        for parameter in self.analytic_height_encoder.parameters():
            parameter.requires_grad_(False)

        # Optional lossless interface used by TemporalBeliefLeapPolicy.  The
        # established depth latent remains the actor input; the temporal
        # terrain representation can only add a bounded residual.  Both the
        # explicit alpha=0 branch and the zero final layer protect the base
        # policy at initialization.
        self.use_belief_residual_adapter = bool(
            use_belief_residual_adapter
        )
        self.belief_target_course_index = (
            None if belief_target_course_index is None
            else int(belief_target_course_index)
        )
        self.belief_residual_near_x_cutoff = (
            None if belief_residual_near_x_cutoff is None
            else float(belief_residual_near_x_cutoff)
        )
        self.belief_residual_near_x_temperature = float(
            belief_residual_near_x_temperature
        )
        if self.belief_residual_near_x_temperature <= 0.0:
            raise ValueError(
                "belief_residual_near_x_temperature must be positive"
            )
        belief_adapter_hidden_size = int(belief_adapter_hidden_size)
        if belief_adapter_hidden_size <= 0:
            raise ValueError("belief_adapter_hidden_size must be positive")
        if not 0.0 <= float(belief_fusion_alpha) <= 1.0:
            raise ValueError("belief_fusion_alpha must be in [0, 1]")
        self.belief_adapter = MlpModel(
            depth_latent_size,
            [belief_adapter_hidden_size],
            output_size=depth_latent_size,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.belief_adapter.model[-1].weight)
        torch.nn.init.zeros_(self.belief_adapter.model[-1].bias)
        self.register_buffer(
            "belief_fusion_alpha",
            torch.tensor(float(belief_fusion_alpha), dtype=torch.float32),
        )
        # A separate, zero-initialized residual gives the first jump enough
        # local control authority without modifying the admitted Gap2
        # adapter.  Its gate is built only from deployable course-0 belief:
        # it opens on the final approach and closes after the believed far
        # edge has passed the base.  The explicit alpha buffer keeps legacy
        # checkpoints bitwise unchanged until this path is deliberately
        # enabled by the selective training entry point.
        gap1_phase_adapter_hidden_size = int(
            gap1_phase_adapter_hidden_size
        )
        if gap1_phase_adapter_hidden_size <= 0:
            raise ValueError(
                "gap1_phase_adapter_hidden_size must be positive"
            )
        if not 0.0 <= float(gap1_phase_adapter_alpha) <= 1.0:
            raise ValueError("gap1_phase_adapter_alpha must be in [0, 1]")
        if not 0.0 <= float(gap1_phase_residual_scale) <= 1.0:
            raise ValueError("gap1_phase_residual_scale must be in [0, 1]")
        self.gap1_phase_near_x_start = float(gap1_phase_near_x_start)
        self.gap1_phase_far_x_end = float(gap1_phase_far_x_end)
        self.gap1_phase_gate_temperature = float(
            gap1_phase_gate_temperature
        )
        if self.gap1_phase_gate_temperature <= 0.0:
            raise ValueError(
                "gap1_phase_gate_temperature must be positive"
            )
        if self.gap1_phase_near_x_start <= self.gap1_phase_far_x_end:
            raise ValueError(
                "gap1_phase_near_x_start must exceed "
                "gap1_phase_far_x_end"
            )
        # Gap geometry alone cannot identify mass/COM/friction/motor changes.
        # Concatenate the frozen recurrent estimator feature, which is built
        # exclusively from deployable proprioceptive history, so the local
        # correction can condition on the observed robot dynamics.
        self.gap1_phase_uses_proprio_history = True
        self.gap1_phase_adapter = MlpModel(
            depth_latent_size + estimator_latent_size,
            [gap1_phase_adapter_hidden_size],
            output_size=depth_latent_size,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(self.gap1_phase_adapter.model[-1].weight)
        torch.nn.init.zeros_(self.gap1_phase_adapter.model[-1].bias)
        self.register_buffer(
            "gap1_phase_adapter_alpha",
            torch.tensor(
                float(gap1_phase_adapter_alpha), dtype=torch.float32
            ),
        )
        # Keep the Gap1 controller's authority independent of the admitted
        # Gap2 belief blend.  The default 0.05 exactly preserves checkpoints
        # trained under the former shared global-alpha expression, while a
        # selective stage can grant more local authority without amplifying
        # the Gap2 residual.  Global alpha=0 remains the hard lossless switch.
        self.register_buffer(
            "gap1_phase_residual_scale",
            torch.tensor(float(gap1_phase_residual_scale), dtype=torch.float32),
        )
        # A supervised system-identification head turns the estimator GRU's
        # deployable proprioceptive history into an explicit dynamics belief:
        # friction, COM xyz, added mass and twelve motor-strength offsets.
        # Only that bounded belief reaches the action adapter, preventing the
        # control loss from silently bypassing the interpretable bottleneck.
        self.use_dynamics_belief_adapter = bool(
            use_dynamics_belief_adapter
        )
        self.dynamics_belief_dim = int(dynamics_belief_dim)
        dynamics_belief_hidden_size = int(dynamics_belief_hidden_size)
        if self.dynamics_belief_dim <= 0:
            raise ValueError("dynamics_belief_dim must be positive")
        if dynamics_belief_hidden_size <= 0:
            raise ValueError(
                "dynamics_belief_hidden_size must be positive"
            )
        if not 0.0 <= float(dynamics_fusion_alpha) <= 1.0:
            raise ValueError("dynamics_fusion_alpha must be in [0, 1]")
        if not 0.0 <= float(dynamics_residual_scale) <= 1.0:
            raise ValueError("dynamics_residual_scale must be in [0, 1]")
        # Keep system identification isolated from the admitted velocity
        # estimator.  Fine-tuning memory_s changed the substituted velocity
        # and therefore perturbed legacy actions even with belief alpha zero.
        # This copied GRU sees the identical deployment-safe proprio stream,
        # but its state and gradients are entirely independent.
        self.dynamics_memory = copy.deepcopy(self.memory_s)
        self.dynamics_belief_head = MlpModel(
            estimator_latent_size,
            [dynamics_belief_hidden_size],
            output_size=self.dynamics_belief_dim,
            nonlinearity="ELU",
        )
        self.dynamics_belief_adapter = MlpModel(
            self.dynamics_belief_dim,
            [dynamics_belief_hidden_size],
            output_size=depth_latent_size,
            nonlinearity="ELU",
        )
        torch.nn.init.zeros_(
            self.dynamics_belief_adapter.model[-1].weight
        )
        torch.nn.init.zeros_(
            self.dynamics_belief_adapter.model[-1].bias
        )
        self.register_buffer(
            "dynamics_fusion_alpha",
            torch.tensor(float(dynamics_fusion_alpha), dtype=torch.float32),
        )
        self.register_buffer(
            "dynamics_residual_scale",
            torch.tensor(float(dynamics_residual_scale), dtype=torch.float32),
        )

        self._gap_geometry_state = None
        self._gap_confidence_state = None
        self._previous_depth_latent_state = None
        self._height_residual_state = None
        self._height_memory_valid_state = None
        self._ego_motion_history_state = None
        self._temporal_depth_feature_state = None
        self._temporal_proprio_state = None
        self._temporal_history_valid_state = None
        self._multi_gap_actor_embedding = False
        self._active_gap_hidden = None
        self._active_masks = None
        self._auxiliary_predictions = {}
        # Evaluation-only overrides.  They are deliberately configured after
        # checkpoint loading and require an explicit, per-observation GT
        # snapshot, so training cannot accidentally consume privileged data.
        self._module_audit_options = {
            "oracle_gap": False,
            "oracle_motion": False,
            "oracle_base_height": False,
            "visual_only": False,
            "memory_only": False,
            "stale_safe": False,
            "oracle_terrain_latent": False,
            # Deterministic causal ablation: associate every environment with
            # the simultaneous TTBE belief from the preceding environment.
            # This never enters training and requires a batch size > 1 to
            # have an effect.
            "belief_shuffle": False,
            # Causal dynamics ablation: give each environment the simultaneous
            # inferred robot configuration from the preceding environment.
            "dynamics_shuffle": False,
        }
        self._module_audit_supervision = None
        self._terrain_teacher_forcing = None
        self._terrain_teacher_forcing_probability = 0.0
        self._active_observations = None
        self._latest_interval_raw = None
        self._latest_matched_translation_applied = None

    def configure_module_audit(self, **options):
        """配置模块审计选项（仅用于评估/诊断，不进入部署前向）

        支持的审计模式：
          - oracle_gap: 用 GT 几何替代视觉检测，用于验证 actor 在完美地形下的能力
          - oracle_motion: 用 GT ego motion 替代学习式预测
          - oracle_base_height: 用 GT 机身高度
          - oracle_terrain_latent: 用 GT terrain latent
          - visual_only: 仅使用当前视觉，关闭记忆传播
          - memory_only: 仅使用传播记忆，拒绝所有视觉写入
          - stale_safe: 使用仿真 GT 新帧标志（诊断用，部署侧应使用 depth_change 规则）
          - belief_shuffle: 在并行环境之间循环错配 belief，仅用于因果消融

        约束：
          - visual_only, memory_only, stale_safe 互斥（同时启用多个会冲突）
          - oracle_gap 与任何 gate 模式互斥（oracle_gap 已内置新/旧帧行为）
        """
        unknown = set(options) - set(self._module_audit_options)
        if unknown:
            raise ValueError(f"Unknown module-audit options: {sorted(unknown)}")
        configured = dict(self._module_audit_options)
        configured.update({name: bool(value) for name, value in options.items()})
        gate_modes = ("visual_only", "memory_only", "stale_safe")
        if sum(configured[name] for name in gate_modes) > 1:
            raise ValueError(
                "visual_only, memory_only and stale_safe are mutually exclusive"
            )
        if configured["oracle_gap"] and any(
            configured[name] for name in gate_modes
        ):
            raise ValueError(
                "oracle_gap already defines new/stale-frame fusion behavior"
            )
        self._module_audit_options = configured

    def load_state_dict(self, state_dict, strict=True):
        """加载 checkpoint：自动补全可选模块的权重

        旧版 checkpoint（如 model_2716 之前）可能缺少以下可选模块的权重：
          - terrain_depth_residual
          - terrain_detail_encoder
          - analytic_height_encoder
          - 各类 visual_height / visual_gap 头

        本方法检测缺失的可选前缀，并从当前模型同步权重，避免严格加载失败。
        这使得新旧 checkpoint 可以相互加载。
        """
        optional_prefixes = (
            "terrain_depth_residual.",
            "terrain_detail_encoder.",
            "analytic_height_encoder.",
            "visual_height_head.",
            "visual_height_confidence_head.",
            "visual_height_spatial_head.",
            "visual_height_spatial_raster_head.",
            "visual_height_spatial_row_head.",
            "visual_gap_interval_head.",
            "visual_gap_multi_interval_head.",
            "visual_height_vertical_decoder.",
            "visual_height_profile_head.",
            "visual_height_spatial_profile_head.",
            "visual_gap_spatial_head.",
            "temporal_gap_reprojection_head.",
            "temporal_gap_geometry_observer.",
            "height_measurement_grid",
            "belief_adapter.",
            "belief_fusion_alpha",
            "dynamics_belief_head.",
            "dynamics_belief_adapter.",
            "dynamics_memory.",
            "dynamics_fusion_alpha",
            "dynamics_residual_scale",
        )
        # A legacy checkpoint has no dedicated dynamics GRU.  Initialize it
        # from that checkpoint's trained estimator GRU, rather than retaining
        # unrelated constructor randomness.  The two modules are independent
        # after loading.
        if not any(
            name.startswith("dynamics_memory.") for name in state_dict
        ):
            upgraded = state_dict.copy()
            if hasattr(state_dict, "_metadata"):
                upgraded._metadata = state_dict._metadata
            current = super().state_dict()
            for name in current:
                if not name.startswith("dynamics_memory."):
                    continue
                source_name = "memory_s." + name[len("dynamics_memory."):]
                if source_name in state_dict:
                    upgraded[name] = state_dict[source_name].clone()
            state_dict = upgraded
        # The course-specific temporal correction heads are a zero-initialized
        # backward-compatible extension of an already present optional module.
        # Fill missing individual parameters even when the legacy checkpoint
        # already contains the rest of temporal_gap_geometry_observer.
        course_residual_prefix = (
            "temporal_gap_geometry_observer.course_residual_heads."
        )
        current = super().state_dict()
        missing_course_residual = any(
            name.startswith(course_residual_prefix) and name not in state_dict
            for name in current
        )
        if missing_course_residual:
            upgraded = state_dict.copy()
            if hasattr(state_dict, "_metadata"):
                upgraded._metadata = state_dict._metadata
            upgraded.update({
                name: value
                for name, value in current.items()
                if name.startswith(course_residual_prefix)
                and name not in state_dict
            })
            state_dict = upgraded
        missing_optional = any(
            not any(name.startswith(prefix) for name in state_dict)
            for prefix in optional_prefixes
        )
        if missing_optional:
            state_dict = dict(state_dict)
            current = super().state_dict()
            for prefix in optional_prefixes:
                if any(name.startswith(prefix) for name in state_dict):
                    continue
                state_dict.update({
                    name: value
                    for name, value in current.items()
                    if name.startswith(prefix)
                })
        return super().load_state_dict(state_dict, strict=strict)

    def set_belief_fusion_alpha(self, alpha):
        """Set the deployable latent-residual blend without replacing it."""
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("belief fusion alpha must be in [0, 1]")
        self.belief_fusion_alpha.fill_(alpha)

    def set_gap1_phase_adapter_alpha(self, alpha):
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("gap1 phase adapter alpha must be in [0, 1]")
        self.gap1_phase_adapter_alpha.fill_(alpha)

    def set_gap1_phase_residual_scale(self, scale):
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError("gap1 phase residual scale must be in [0, 1]")
        self.gap1_phase_residual_scale.fill_(scale)

    def set_dynamics_fusion_alpha(self, alpha):
        """Set the explicit proprioceptive dynamics-belief blend."""
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("dynamics fusion alpha must be in [0, 1]")
        self.dynamics_fusion_alpha.fill_(alpha)

    def set_dynamics_residual_scale(self, scale):
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError("dynamics residual scale must be in [0, 1]")
        self.dynamics_residual_scale.fill_(scale)

    @staticmethod
    def gap1_phase_window_gate(
        near_x,
        far_x,
        near_x_start,
        far_x_end,
        temperature,
    ):
        """Smooth deployable gate for Gap1 takeoff and immediate landing."""
        approach = torch.sigmoid(
            (float(near_x_start) - near_x) / float(temperature)
        )
        not_past = torch.sigmoid(
            (far_x - float(far_x_end)) / float(temperature)
        )
        return (approach * not_past).clamp(0.0, 1.0)

    def initialize_analytic_height_encoder(self, teacher_encoder):
        """安装并冻结教师 height encoder 作为解析桥

        该编码器将 Gap 几何重建的 21×11 height raster 编码为 terrain latent，
        与教师 actor 消费的同形式 latent 对齐。冻结后不参与梯度更新。
        """
        self.analytic_height_encoder.load_state_dict(
            teacher_encoder.state_dict(), strict=True
        )
        for parameter in self.analytic_height_encoder.parameters():
            parameter.requires_grad_(False)

    def reconstruct_height_measurements(
        self, gap_geometry, gap_confidence, base_height
    ):
        """根据 Gap 几何重建教师 21×11 归一化高度栅格

        将 Gap 的 [near_x, near_y, far_x, far_y, width, depth, heading]
        投影到教师的固定局部高度扫描网格上：
          - 按 heading 旋转到当前 yaw 对齐坐标系
          - 仅在置信度超过 analytic_gap_confidence_threshold 时激活
          - 输出与教师 height_measurements 同形的 [batch, 21*11] 张量

        这是 actor 观测空间不变的物理依据：actor 始终收到与教师相同的
        terrain_latent 维度。
        """
        grid = self.height_measurement_grid.to(
            device=gap_geometry.device, dtype=gap_geometry.dtype
        )
        grid = grid.reshape(
            *((1,) * (gap_geometry.ndim - 2)), 1, grid.shape[0], 2
        )
        near = gap_geometry[..., :, None, 0:2]
        heading = gap_geometry[..., :, None, 6]
        relative = grid - near
        along = (
            relative[..., 0] * torch.cos(heading)
            + relative[..., 1] * torch.sin(heading)
        )
        active = (
            (
                gap_confidence > self.analytic_gap_confidence_threshold
            )[..., :, None]
            & (
                gap_geometry[..., :, None, 2]
                >= self.height_measurement_grid[:, 0].min() - 0.05
            )
        )
        inside = (
            active
            & (along >= 0.0)
            & (along <= gap_geometry[..., :, None, 4])
        )
        depths = torch.where(
            inside,
            gap_geometry[..., :, None, 5],
            torch.zeros_like(along),
        ).amax(dim=-2)
        raw_heights = base_height + self.height_measurements_offset + depths
        return raw_heights.clamp(-1.0, 1.0) * self.height_measurements_scale

    def set_module_audit_supervision(self, supervision):
        """设置模块审计所需的仿真 GT 标签

        这些标签仅用于计算监督损失和诊断审计，不进入 actor 前向观测。
        每个审计模式需要不同的 GT 字段：
          - depth_is_new: 基础（所有审计模式都需要）
          - gap_geometry_gt, gap_valid_gt, gap_future_gt: oracle_gap 需要
          - ego_motion_gt: oracle_motion 需要
          - base_height_gt: oracle_base_height 需要
          - terrain_latent_gt: oracle_terrain_latent 需要
        """
        supervision_required = any(
            enabled
            for name, enabled in self._module_audit_options.items()
            if name not in ("belief_shuffle", "dynamics_shuffle")
        )
        if not supervision_required:
            self._module_audit_supervision = None
            return
        required = {"depth_is_new"}
        if self._module_audit_options["oracle_gap"]:
            required.update(("gap_geometry_gt", "gap_valid_gt", "gap_future_gt"))
        if self._module_audit_options["oracle_motion"]:
            required.add("ego_motion_gt")
        if self._module_audit_options["oracle_base_height"]:
            required.add("base_height_gt")
        if self._module_audit_options["oracle_terrain_latent"]:
            required.add("terrain_latent_gt")
        missing = required - set(supervision)
        if missing:
            raise KeyError(f"Module audit supervision is missing: {sorted(missing)}")
        self._module_audit_supervision = supervision

    def _module_audit_tensor(self, name, reference):
        if self._module_audit_supervision is None:
            raise RuntimeError(
                "Module audit is enabled but supervision was not set for this step"
            )
        value = self._module_audit_supervision[name]
        value = self._align_supervision_gap_slots(name, value, reference)
        return value.to(device=reference.device, dtype=reference.dtype)

    @staticmethod
    def _align_supervision_gap_slots(name, value, reference):
        """Crop a longer-course label to the policy's admitted prefix."""
        if name == "gap_geometry_gt":
            slots = reference.shape[-2]
            if value.shape[-2] < slots:
                raise ValueError("Gap geometry supervision has too few slots")
            return value[..., :slots, :]
        if name in ("gap_valid_gt", "gap_future_gt", "gap_visible_gt"):
            slots = reference.shape[-1]
            if value.shape[-1] < slots:
                raise ValueError("Gap mask supervision has too few slots")
            return value[..., :slots]
        return value

    def set_terrain_teacher_forcing(self, supervision, probability):
        """在监督训练期间混合 GT terrain 到 actor 输入

        辅助预测和时序记忆仍走部署侧预测路径。仅混合
        fused_terrain_encoder 的输入，防止 actor 学会不依赖深度的跳跃相位。
        每批数据以 probability 概率使用 GT terrain，否则使用预测 terrain。
        """
        probability = float(probability)
        if probability < 0.0 or probability > 1.0:
            raise ValueError("terrain teacher-forcing probability must be in [0, 1]")
        required = ("gap_geometry_gt", "gap_valid_gt", "gap_future_gt")
        missing = [name for name in required if not hasattr(supervision, name)]
        if missing:
            raise KeyError(
                f"Terrain teacher forcing is missing fields: {sorted(missing)}"
            )
        self._terrain_teacher_forcing = supervision
        self._terrain_teacher_forcing_probability = probability

    def clear_terrain_teacher_forcing(self):
        self._terrain_teacher_forcing = None
        self._terrain_teacher_forcing_probability = 0.0

    def _teacher_forcing_tensor(self, name, reference):
        value = getattr(self._terrain_teacher_forcing, name)
        value = self._align_supervision_gap_slots(name, value, reference)
        return value.to(device=reference.device, dtype=reference.dtype)

    @staticmethod
    def propagate_gap_geometry(gap_geometry, ego_motion):
        """将上一帧的 Gap 几何变换到当前 yaw 对齐坐标系

        输入：
          - gap_geometry: [batch, slots, 7] Gap 几何
          - ego_motion: [batch, 6] 自运动 [dx, dy, dz, droll, dpitch, dyaw]

        变换规则：
          - 近沿/远沿坐标按 dyaw 旋转后平移
          - width 和 depth 不变（标量不变量）
          - heading 在 yaw 差值下归一化到 [-pi, pi]

        这是时序记忆传播的核心：视觉观测到的 Gap 位置通过此函数
        在控制步间持续传播，不受单帧视觉退化影响。
        """
        dx = ego_motion[..., 0].unsqueeze(-1)
        dy = ego_motion[..., 1].unsqueeze(-1)
        dyaw = ego_motion[..., 5].unsqueeze(-1)
        cos_yaw = torch.cos(dyaw)
        sin_yaw = torch.sin(dyaw)

        def transform(x, y):
            shifted_x = x - dx
            shifted_y = y - dy
            return (
                cos_yaw * shifted_x + sin_yaw * shifted_y,
                -sin_yaw * shifted_x + cos_yaw * shifted_y,
            )

        near_x, near_y = transform(gap_geometry[..., 0], gap_geometry[..., 1])
        far_x, far_y = transform(gap_geometry[..., 2], gap_geometry[..., 3])
        heading = torch.atan2(
            torch.sin(gap_geometry[..., 6] - dyaw),
            torch.cos(gap_geometry[..., 6] - dyaw),
        )
        return torch.stack((
            near_x,
            near_y,
            far_x,
            far_y,
            gap_geometry[..., 4],
            gap_geometry[..., 5],
            heading,
        ), dim=-1)

    def _decode_visual_gaps(self, depth_latent, spatial_gap_prediction=None):
        """从深度 latent 解码多 Gap 检测

        支持两种输入路径：
          1. 标准路径：使用 visual_gap_head（MLP，输出 [slots, gap_feature_dim+1]）
          2. 空间路径：直接使用 spatial_gap_prediction（来自 spatial head）

        输出后处理：
          - 近/远沿：直接回归
          - 宽度：softplus 保证非负
          - 深度：softplus 保证非负
          - 朝向：tanh → [-pi, pi]
          - 置信度：sigmoid → [0, 1]
        """
        raw = (
            self.visual_gap_head(depth_latent)
            if spatial_gap_prediction is None
            else spatial_gap_prediction
        ).reshape(
            *depth_latent.shape[:-1], self.max_gap_slots,
            self.gap_feature_dim + 1,
        )
        if spatial_gap_prediction is not None and self.bounded_spatial_gap_head:
            # Dedicated spatial observer semantics. Keeping near and width
            # bounded prevents rare images from creating metre-scale tracks,
            # while preserving the full 2-D encoder feature map (the compact
            # interval head averages the lateral feature dimension away).
            near_x = -0.5 + 3.0 * torch.sigmoid(raw[..., 0:1])
            near_y = 3.5 * torch.tanh(raw[..., 1:2])
            width = 0.2 + 0.7 * torch.sigmoid(raw[..., 4:5])
            heading = 0.5 * math.pi * torch.tanh(raw[..., 6:7])
            far_x = near_x + width * torch.cos(heading)
            far_y = near_y + width * torch.sin(heading)
            geometry = torch.cat((
                near_x,
                near_y,
                far_x,
                far_y,
                width,
                F.softplus(raw[..., 5:6]),
                heading,
            ), dim=-1)
        else:
            geometry = torch.cat((
                raw[..., :4],
                F.softplus(raw[..., 4:6]),
                math.pi * torch.tanh(raw[..., 6:7]),
            ), dim=-1)
        confidence = torch.sigmoid(raw[..., self.gap_feature_dim])
        return geometry, confidence

    def associate_gap_candidates(
        self,
        propagated_gap,
        propagated_confidence,
        visual_gap,
        visual_confidence,
        visual_write_mask,
        translation_update_mask=None,
        visual_frame_mask=None,
    ):
        """将视觉检测候选与持久记忆槽位关联

        核心问题：视觉检测器的输出槽是"局部排名"而非"物理身份"。
        Gap1 通过后，Gap2 会从视觉 slot 1 变成 slot 0。如果按槽位索引匹配，
        就会覆盖或重复记忆。

        匹配策略（贪心）：
          1. 用近沿和远沿作为稳定物理身份特征
          2. 近/远沿误差 < gap_association_distance_threshold 或重叠 >= gap_association_min_overlap 视为同一条 Gap
          3. 保留课程顺序：不允许视觉 rank 跳过未匹配的课程槽位（防止 Gap1 图像被误标为 Gap2）
          4. 优先选择物理重叠最大的记忆区间
          5. 未匹配的新检测插入空槽（需满足 gap_new_object_min_platform 分离条件）

        置信度语义：
          - 正值 (>0.05)：活跃记忆
          - 负值 (-1.5 ~ 0)：暂存（待第二帧确认）
          - 0：空槽
          - 负值 (<-1.5)：墓碑（已退役，不可复活）

        匹配成功后可选执行纵向平移校正（controlled by correct_matched_gap_translation）。
        """
        associated_gap = propagated_gap.clone()
        associated_confidence = propagated_confidence.clone()
        written = torch.zeros_like(propagated_confidence, dtype=torch.bool)
        translation_applied = torch.zeros_like(
            propagated_confidence, dtype=torch.bool
        )

        for visual_slot in range(self.max_gap_slots):
            candidate_gap = visual_gap[..., visual_slot, :]
            candidate_confidence = visual_confidence[..., visual_slot]
            candidate_valid = visual_write_mask[..., visual_slot]

            tentative_memory = (
                (associated_confidence < 0.0)
                & (associated_confidence > -1.5)
            )
            occupied_memory = (
                associated_confidence > self.memory_valid_threshold
            ) | tentative_memory
            matchable_memory = occupied_memory & (~written)
            near_error = torch.abs(
                associated_gap[..., 0] - candidate_gap[..., None, 0]
            )
            far_error = torch.abs(
                associated_gap[..., 2] - candidate_gap[..., None, 2]
            )
            edge_error = torch.maximum(near_error, far_error)
            overlap = (
                torch.minimum(
                    associated_gap[..., 2], candidate_gap[..., None, 2]
                )
                - torch.maximum(
                    associated_gap[..., 0], candidate_gap[..., None, 0]
                )
            )
            same_identity = matchable_memory & (
                (edge_error < self.gap_association_distance_threshold)
                | (overlap >= self.gap_association_min_overlap)
            )
            # Course identities and visual ranks share the same longitudinal
            # order. Never skip an earlier live identity merely because drift
            # makes a later identity geometrically closer: that is precisely
            # how a late Gap-1 image can be relabelled as Gap 2. If the first
            # unmatched course is inconsistent, reject this visual candidate;
            # a later rank may not use it to overwrite downstream history.
            first_matchable_slot = matchable_memory.to(torch.int64).argmax(
                dim=-1
            )
            first_matchable = F.one_hot(
                first_matchable_slot, num_classes=self.max_gap_slots
            ).bool() & matchable_memory.any(dim=-1, keepdim=True)
            first_matchable_far = torch.gather(
                associated_gap[..., 2],
                -1,
                first_matchable_slot.unsqueeze(-1),
            ).squeeze(-1)
            clearly_beyond_first = (
                candidate_gap[..., 0] - first_matchable_far
                >= self.gap_association_skip_min_platform
            )
            same_identity = same_identity & (
                first_matchable | clearly_beyond_first.unsqueeze(-1)
            )
            # Prefer the memory interval with the greatest physical overlap.
            # If none overlaps, fall back to the closest pair of edges.  This
            # prevents the same Gap from being duplicated when perspective
            # makes a near-field detector shift both edges, while a real next
            # Gap remains separated by the intervening platform.
            match_cost = torch.where(
                overlap >= self.gap_association_min_overlap,
                -overlap,
                edge_error,
            )
            match_cost = torch.where(
                same_identity,
                match_cost,
                torch.full_like(match_cost, torch.inf),
            )
            best_cost, best_slot = match_cost.min(dim=-1)
            matched = candidate_valid & torch.isfinite(best_cost)

            # Zero confidence denotes a never-assigned course identity. A
            # negative value is a persistent retirement tombstone: it is not
            # actor-visible and can never be reused by a later visual rank.
            # This gives the fixed-size queue a monotonic course index without
            # adding privileged pose or simulator Gap identifiers.
            empty_memory = associated_confidence == 0.0
            empty_slot = empty_memory.to(torch.int64).argmax(dim=-1)
            has_empty_slot = empty_memory.any(dim=-1)
            known_identity = associated_confidence != 0.0
            furthest_known_far = torch.where(
                known_identity,
                associated_gap[..., 2],
                torch.full_like(associated_gap[..., 2], -torch.inf),
            ).amax(dim=-1)
            has_known_gap = known_identity.any(dim=-1)
            has_course_capacity = (
                known_identity.sum(dim=-1) < self.max_course_gaps
            )
            separated_new_object = (
                candidate_gap[..., 0] - furthest_known_far
                >= self.gap_new_object_min_platform
            )
            can_create_identity = (~has_known_gap) | separated_new_object
            inserted = (
                candidate_valid & (~matched) & has_empty_slot
                & can_create_identity & has_course_capacity
            )
            target_slot = torch.where(matched, best_slot, empty_slot)
            matched_confidence = torch.gather(
                associated_confidence, -1, best_slot.unsqueeze(-1)
            ).squeeze(-1)
            matched_prior = self.use_regular_gap_prior & matched & (
                matched_confidence > 0.0
            ) & (
                matched_confidence
                <= self.regular_gap_prior_confidence + 1.0e-6
            )
            matched_tentative = matched & (
                (matched_confidence < 0.0) & (matched_confidence > -1.5)
            )
            # A fixed-layout prior is history, not an empty slot. Confirming
            # it raises confidence and may apply the bounded common-translation
            # correction below, but may not replace its full interval shape.
            # Otherwise one high-confidence distance jump bypasses the
            # innovation limit merely because the track began as a prior.
            safe_full_refresh = torch.full_like(matched, True)
            if self.update_matched_gap_memory_when_dynamics_safe:
                safe_full_refresh = (
                    torch.zeros_like(matched)
                    if translation_update_mask is None
                    else translation_update_mask[..., visual_slot]
                )
            update_existing = matched & (
                matched_tentative
                | (self.update_matched_gap_memory & safe_full_refresh)
            )
            assigned = matched | inserted
            update = (update_existing | inserted).unsqueeze(-1)
            target_one_hot = F.one_hot(
                target_slot, num_classes=self.max_gap_slots
            ).bool()
            slot_update = target_one_hot & update
            slot_assigned = target_one_hot & assigned.unsqueeze(-1)
            old_target_gap = torch.gather(
                associated_gap,
                -2,
                target_slot.unsqueeze(-1).unsqueeze(-1).expand(
                    *target_slot.shape, 1, self.gap_feature_dim
                ),
            ).squeeze(-2)
            blended_candidate = (
                self.matched_gap_geometry_update_gain * candidate_gap
                + (1.0 - self.matched_gap_geometry_update_gain)
                * old_target_gap
            )
            candidate_for_update = torch.where(
                (matched & ~matched_tentative).unsqueeze(-1),
                blended_candidate,
                candidate_gap,
            )
            associated_gap = torch.where(
                slot_update.unsqueeze(-1),
                candidate_for_update.unsqueeze(-2),
                associated_gap,
            )
            if self.correct_matched_gap_translation:
                # A new frame gives a fresh range anchor even when violent
                # pitch makes its apparent width/depth unreliable. Correct
                # only the common longitudinal translation of an existing
                # interval; preserve the historical width and depth that were
                # estimated before takeoff. This also arrests drift from the
                # conservative command-based ego-motion propagation.
                old_near = torch.gather(
                    associated_gap[..., 0], -1, target_slot.unsqueeze(-1)
                ).squeeze(-1)
                delta_x = candidate_gap[..., 0] - old_near
                innovation_safe = (
                    torch.abs(delta_x)
                    <= self.matched_gap_translation_max_innovation
                )
                target_is_close = torch.gather(
                    associated_gap[..., 0], -1, target_slot.unsqueeze(-1)
                ).squeeze(-1) <= self.matched_gap_translation_hold_near_x
                translation_allowed = matched & innovation_safe & (~target_is_close)
                if translation_update_mask is not None:
                    translation_allowed = (
                        translation_allowed
                        & translation_update_mask[..., visual_slot]
                    )
                delta_x = delta_x * self.matched_gap_translation_gain
                translated_gap = associated_gap.clone()
                translated_gap[..., 0] = associated_gap[..., 0] + (
                    target_one_hot.to(associated_gap.dtype)
                    * delta_x.unsqueeze(-1)
                )
                translated_gap[..., 2] = associated_gap[..., 2] + (
                    target_one_hot.to(associated_gap.dtype)
                    * delta_x.unsqueeze(-1)
                )
                associated_gap = torch.where(
                    translation_allowed.unsqueeze(-1).unsqueeze(-1),
                    translated_gap,
                    associated_gap,
                )
                translation_applied = translation_applied | (
                    target_one_hot & translation_allowed.unsqueeze(-1)
                )
            # A reliable re-observation confirms that the persistent object
            # still exists even when geometry ownership stays with the smooth
            # ego-motion propagation path.
            needs_confirmation = inserted & self.confirm_new_gap_with_two_frames
            if self.single_frame_confirm_confidence is not None:
                needs_confirmation = needs_confirmation & (
                    candidate_confidence < self.single_frame_confirm_confidence
                )
            assigned_confidence = torch.where(
                needs_confirmation,
                -candidate_confidence,
                candidate_confidence,
            )
            refreshed_confidence = torch.where(
                (inserted | matched_prior).unsqueeze(-1),
                assigned_confidence.unsqueeze(-1).expand_as(
                    associated_confidence
                ),
                torch.maximum(
                    associated_confidence,
                    assigned_confidence.unsqueeze(-1),
                ),
            )
            associated_confidence = torch.where(
                slot_assigned,
                refreshed_confidence,
                associated_confidence,
            )
            written = written | slot_assigned

        if visual_frame_mask is not None:
            unmatched_tentative = (
                (associated_confidence < 0.0)
                & (associated_confidence > -1.5)
                & (~written)
                & visual_frame_mask.unsqueeze(-1)
            )
            associated_gap = torch.where(
                unmatched_tentative.unsqueeze(-1),
                torch.zeros_like(associated_gap), associated_gap,
            )
            associated_confidence = torch.where(
                unmatched_tentative,
                torch.zeros_like(associated_confidence),
                associated_confidence,
            )

        associated_gap, associated_confidence, order = (
            self.compact_gap_course_queue(
                associated_gap, associated_confidence, return_order=True
            )
        )
        written = torch.gather(written, -1, order)
        self._latest_matched_translation_applied = torch.gather(
            translation_applied, -1, order
        )
        return associated_gap, associated_confidence, written

    def compact_gap_course_queue(
        self, geometry, confidence, return_order=False
    ):
        """将 Gap 槽位排序：未来 Gap 优先、空槽次之、墓碑最后

        排序规则：
          - 活跃槽（confidence > valid_threshold）：按近沿距离升序排列（最近的在前）
          - 暂存槽（-1.5 < confidence < 0）：排在活跃槽之后
          - 空槽（confidence == 0）：排在暂存槽之后
          - 墓碑槽（confidence <= -1.5）：排在最后

        保留墓碑槽的重要性：
          Gap1 退役后留下墓碑，Gap2 从 slot 1 滑到 slot 0 时不会复用
          课程身份，确保课程索引单调递增，防止 Gap1 复活。
        """
        active = confidence > self.memory_valid_threshold
        tentative = (confidence < 0.0) & (confidence > -1.5)
        empty = confidence == 0.0
        group = torch.where(
            active,
            torch.zeros_like(confidence),
            torch.where(
                tentative,
                torch.ones_like(confidence),
                torch.where(empty, torch.full_like(confidence, 2.0),
                            torch.full_like(confidence, 3.0)),
            ),
        )
        sort_key = group * 1000.0 + torch.where(
            active, geometry[..., 0], torch.zeros_like(geometry[..., 0])
        )
        order = torch.argsort(sort_key, dim=-1, stable=True)
        compact_geometry = torch.gather(
            geometry, -2, order.unsqueeze(-1).expand_as(geometry)
        )
        compact_confidence = torch.gather(confidence, -1, order)
        if return_order:
            return compact_geometry, compact_confidence, order
        return compact_geometry, compact_confidence

    def retire_passed_gap_objects(
        self,
        geometry,
        confidence,
        previous_geometry=None,
        previous_confidence=None,
        retirement_event_mask=None,
    ):
        """在部署可实现的跨越事件上单调退役 Gap 轨迹

        退役规则：
          1. 首次退役（Gap1）：远沿 < gap_retire_far_x，不要求动力学掩码
             → 允许 Gap2 在 Gap1 飞行期间成为最近 Gap
          2. 后续退役：远沿 < gap_retire_after_first_far_x，且需要：
             - 当前步接触足数 <= max_contact_feet
             - abs(roll) <= max_abs_roll
             - abs(pitch) <= max_abs_pitch
             - 角速度 <= max_ang_vel
          3. hold_final_gap_until_reset：当所有课程 Gap 已激活时，禁止退役
             → 防止 Gap2 在失败着陆时误退役

        退役后写入墓碑（confidence = -2.0）：
          - 墓碑永久占用课程身份，防止复活
          - 墓碑不进入 actor 观测（clamp_min(0.0) 过滤）
          - 墓碑允许规则先验填充缺失的下游 Gap（Gap2 但不会复活 Gap1）
        """
        active = confidence > self.memory_valid_threshold
        retire_threshold = self.gap_retire_far_x
        if (previous_geometry is None) != (previous_confidence is None):
            raise ValueError(
                "previous_geometry and previous_confidence must be provided together"
            )
        if previous_geometry is not None:
            previous_active = (
                previous_confidence > self.memory_valid_threshold
            )
            retired_count = (
                previous_confidence <= -1.5
            ).sum(dim=-1, keepdim=True)
            requires_dynamics = retired_count > 0
            final_course_active = (
                retired_count >= self.max_course_gaps - 1
            )
            retire_threshold = torch.where(
                requires_dynamics,
                geometry[..., 2].new_full(
                    retired_count.shape, self.gap_retire_after_first_far_x
                ),
                geometry[..., 2].new_full(
                    retired_count.shape, self.gap_retire_far_x
                ),
            )
            retire = active & (geometry[..., 2] < retire_threshold)
            retire = retire & previous_active & (
                previous_geometry[..., 2] >= retire_threshold
            )
            if self.hold_final_gap_until_reset:
                retire = retire & (~final_course_active)
        else:
            requires_dynamics = torch.zeros(
                confidence.shape[:-1] + (1,),
                dtype=torch.bool,
                device=confidence.device,
            )
            retire = active & (geometry[..., 2] < retire_threshold)
        if retirement_event_mask is not None:
            if retirement_event_mask.ndim == retire.ndim - 1:
                retirement_event_mask = retirement_event_mask.unsqueeze(-1)
            retire = retire & ((~requires_dynamics) | retirement_event_mask)
        retired_confidence = torch.where(
            retire, torch.full_like(confidence, -2.0), confidence
        )
        tentative = (
            (retired_confidence < 0.0) & (retired_confidence > -1.5)
        )
        committed_count = (
            (retired_confidence > self.memory_valid_threshold)
            | (retired_confidence <= -1.5)
        ).sum(dim=-1, keepdim=True)
        expire_tentative = tentative & (
            (geometry[..., 2] < self.gap_retire_far_x)
            | (committed_count >= self.max_course_gaps)
        )
        geometry = torch.where(
            expire_tentative.unsqueeze(-1), torch.zeros_like(geometry), geometry
        )
        retired_confidence = torch.where(
            expire_tentative,
            torch.zeros_like(retired_confidence),
            retired_confidence,
        )
        geometry, retired_confidence = self.compact_gap_course_queue(
            geometry, retired_confidence
        )
        return geometry, retired_confidence, retire

    @staticmethod
    def _as_sequence(tensor):
        if tensor.ndim == 2:
            return tensor.unsqueeze(0), True
        return tensor, False

    def decay_gap_confidence(self, confidence):
        """衰减测量对象的置信度，同时保持布局先验 actor 可见

        衰减规则：
          - 墓碑槽（confidence < 0）：不衰减，保持原值
          - 普通测量槽（confidence > prior_confidence）：按 memory_confidence_decay 衰减
          - 先验槽（confidence <= regular_gap_prior_confidence）：保持恒定
            → 防止先验在 Gap 进入视野前衰减到零而失效

        这确保了规则先验（regular_gap_prior）在 Gap 不可见时持续为 actor 提供
        下游地形信息，直到视觉检测接管。
        """
        decayed = torch.where(
            confidence < 0.0,
            confidence,
            confidence * self.memory_confidence_decay,
        )
        if not self.use_regular_gap_prior:
            return decayed
        prior_like = (
            (confidence > self.memory_valid_threshold)
            & (confidence <= self.regular_gap_prior_confidence + 1.0e-6)
        )
        return torch.where(
            prior_like,
            torch.full_like(decayed, self.regular_gap_prior_confidence),
            decayed,
        )

    def propagate_height_profile(self, height_residual, ego_motion):
        """将 21 行教师高度残差平移到当前帧

        高度残差是相对于 base_height 的偏差。平移时：
          - 将 21×11 栅格沿 Y 方向取均值得到 21 行 profile
          - 按 ego_motion.dx 偏移 X 坐标
          - 使用 bilinear grid_sample 插值到当前网格
          - 沿 Y 方向广播回 21×11

        这使高度记忆在视觉退化期间也能随本体自运动正确传播。
        """
        batch_size = height_residual.shape[0]
        profile = height_residual.reshape(batch_size, 21, 11).mean(dim=-1)
        grid_x = self.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0]
        source_x = grid_x.unsqueeze(0) + ego_motion[..., 0:1]
        normalized_x = 2.0 * (
            source_x - grid_x[0]
        ) / (grid_x[-1] - grid_x[0]) - 1.0
        sample_grid = torch.stack(
            (normalized_x, torch.zeros_like(normalized_x)), dim=-1
        ).unsqueeze(1)
        propagated = F.grid_sample(
            profile.unsqueeze(1).unsqueeze(2),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1).squeeze(1)
        return propagated.unsqueeze(-1).expand(-1, 21, 11).flatten(start_dim=1)

    def complete_regular_gap_profile(self, height_residual):
        """根据观测到的 Gap 补全下游不可见 Gap 的高度轮廓

        任务地形保证固定的远沿→近沿平台间距（gap_spacing=1.0m）。
        当教师高度扫描首次依赖某条下游 Gap 时，它可能仍被遮挡。

        补全逻辑：
          - 从最远活跃观测段开始
          - 按 regular_gap_spacing 和 regular_gap_width 添加保守宽度的下游 Gap
          - 最多补全 max_gap_slots-1 条（三沟任务最多补 2 条）
          - 空轮廓保持为空（不会在平地/重置帧上幻觉出 Gap1）

        这是部署侧可用的规则先验，不读取仿真 GT。
        """
        profile = height_residual.reshape(-1, 21, 11).mean(dim=-1)
        grid_x = self.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0]
        active = profile > 0.0
        has_gap = active.any(dim=-1)
        far_index = torch.where(
            active,
            torch.arange(21, device=profile.device).unsqueeze(0),
            torch.full_like(profile, -1, dtype=torch.long),
        ).amax(dim=-1)
        far_x = grid_x[far_index.clamp_min(0)]
        depth = torch.where(
            active,
            profile,
            torch.zeros_like(profile),
        ).amax(dim=-1)
        completed = profile
        # At most two downstream gaps are needed for the three-gap task.
        for _ in range(self.max_gap_slots - 1):
            near_x = far_x + self.regular_gap_spacing
            next_far_x = near_x + self.regular_gap_width
            inside = (
                has_gap.unsqueeze(-1)
                & (grid_x.unsqueeze(0) >= near_x.unsqueeze(-1))
                & (grid_x.unsqueeze(0) <= next_far_x.unsqueeze(-1))
            )
            completed = torch.where(
                inside, depth.unsqueeze(-1), completed
            )
            far_x = next_far_x
        return completed.unsqueeze(-1).expand(-1, 21, 11).flatten(start_dim=1)

    def complete_regular_gap_objects(self, geometry, confidence):
        """用部署侧固定布局先验填充课程身份

        先验内容：
          - 第一条 Gap：在 regular_gap_first_near 处初始化（地图先验，非 GT）
          - 后续 Gap：基于最远已知 Gap 的远沿 + gap_spacing 放置
          - 置信度：regular_gap_prior_confidence

        约束：
          - 已存在的活跃/墓碑槽不被覆盖
          - 最多填充 max_course_gaps 条
          - 不生成额外的 Gap（如 Gap4）
        """
        completed_geometry = geometry.clone()
        completed_confidence = confidence.clone()
        if self.regular_gap_first_near is not None:
            no_identity = (completed_confidence == 0.0).all(dim=-1)
            if no_identity.any():
                first_slot = torch.zeros(
                    confidence.shape[0], dtype=torch.long,
                    device=confidence.device,
                )
                first = torch.zeros_like(completed_geometry[..., 0, :])
                first[..., 0] = self.regular_gap_first_near
                first[..., 2] = (
                    self.regular_gap_first_near + self.regular_gap_width
                )
                first[..., 4] = self.regular_gap_width
                first[..., 5] = self.regular_gap_depth
                target = F.one_hot(
                    first_slot, num_classes=self.max_gap_slots
                ).bool() & no_identity.unsqueeze(-1)
                completed_geometry = torch.where(
                    target.unsqueeze(-1), first.unsqueeze(-2),
                    completed_geometry,
                )
                completed_confidence = torch.where(
                    target,
                    torch.full_like(
                        completed_confidence,
                        self.regular_gap_prior_confidence,
                    ),
                    completed_confidence,
                )
        for _ in range(self.max_gap_slots - 1):
            occupied = completed_confidence > self.memory_valid_threshold
            known_identity = occupied | (completed_confidence <= -1.5)
            empty = completed_confidence == 0.0
            needs_slot = (
                known_identity.any(dim=-1)
                & empty.any(dim=-1)
                & (known_identity.sum(dim=-1) < self.max_course_gaps)
            )
            if not needs_slot.any():
                break
            far_key = torch.where(
                known_identity,
                completed_geometry[..., 2],
                torch.full_like(completed_geometry[..., 2], -torch.inf),
            )
            source_slot = far_key.argmax(dim=-1)
            source = torch.gather(
                completed_geometry,
                -2,
                source_slot[..., None, None].expand(
                    *source_slot.shape, 1, self.gap_feature_dim
                ),
            ).squeeze(-2)
            target_slot = empty.to(torch.int64).argmax(dim=-1)
            prior = source.clone()
            prior[..., 0] = source[..., 2] + self.regular_gap_spacing
            prior[..., 2] = prior[..., 0] + self.regular_gap_width
            prior[..., 4] = self.regular_gap_width
            target = F.one_hot(
                target_slot, num_classes=self.max_gap_slots
            ).bool() & needs_slot.unsqueeze(-1)
            completed_geometry = torch.where(
                target.unsqueeze(-1), prior.unsqueeze(-2), completed_geometry
            )
            completed_confidence = torch.where(
                target,
                torch.full_like(
                    completed_confidence, self.regular_gap_prior_confidence
                ),
                completed_confidence,
            )
        return self.compact_gap_course_queue(
            completed_geometry, completed_confidence
        )

    def height_profile_to_gap_objects(
        self, height_residual, height_confidence
    ):
        """将连通行扫描行转换为距离有序的 Gap 对象

        输入是 21×11 教师高度栅格和对应的置信度栅格。转换步骤：
          1. 沿 Y 方向取均值得到 21 行 profile
          2. 用连通分量标记（连续活跃行组成一个组件）
          3. 每个组件的近沿=最小编号行中心-0.05m，远沿=最大编号行中心+0.05m
          4. 宽度=远沿-近沿，深度=组件最大高度
          5. 置信度=组件最大置信度

        关键设计：不将每个阈值跨越视为 confidence=1，而是保留原始置信度。
        这防止了单帧平地假阳性产生持久物理身份。
        """
        leading_shape = height_residual.shape[:-1]
        residual = height_residual.reshape(-1, 21, 11).mean(dim=-1)
        confidence = height_confidence.reshape(-1, 21, 11).mean(dim=-1)
        active = residual > 0.0
        previous_active = F.pad(active[:, :-1], (1, 0))
        component_id = torch.cumsum(
            (active & ~previous_active).to(torch.long), dim=-1
        ) - 1
        grid_x = self.height_measurement_grid.reshape(21, 11, 2)[:, 0, 0]
        geometry = residual.new_zeros(
            residual.shape[0], self.max_gap_slots, self.gap_feature_dim
        )
        object_confidence = residual.new_zeros(
            residual.shape[0], self.max_gap_slots
        )
        indices = torch.arange(21, device=residual.device).unsqueeze(0)
        for slot in range(self.max_gap_slots):
            component = active & (component_id == slot)
            valid = component.any(dim=-1)
            near_index = torch.where(
                component, indices, torch.full_like(indices, 21)
            ).amin(dim=-1).clamp_max(20)
            far_index = torch.where(
                component, indices, torch.full_like(indices, -1)
            ).amax(dim=-1).clamp_min(0)
            # Each row represents the center of a 0.1 m teacher-scan cell.
            # Expand half a cell at each edge to recover physical boundaries.
            near_x = grid_x[near_index] - 0.05
            far_x = grid_x[far_index] + 0.05
            depth = torch.where(
                component, residual, torch.zeros_like(residual)
            ).amax(dim=-1) / self.height_measurements_scale
            component_confidence = torch.where(
                component, confidence, torch.zeros_like(confidence)
            ).amax(dim=-1)
            geometry[:, slot, 0] = torch.where(
                valid, near_x, torch.zeros_like(near_x)
            )
            geometry[:, slot, 2] = torch.where(
                valid, far_x, torch.zeros_like(far_x)
            )
            geometry[:, slot, 4] = torch.where(
                valid, far_x - near_x, torch.zeros_like(far_x)
            )
            geometry[:, slot, 5] = torch.where(
                valid, depth, torch.zeros_like(depth)
            )
            # Preserve calibrated interval presence. Treating every threshold
            # crossing as confidence 1 turned a single flat-frame false alarm
            # into a persistent physical identity. The normal >0.8 geometry
            # write threshold now controls admission to temporal memory.
            object_confidence[:, slot] = torch.where(
                valid,
                component_confidence,
                torch.zeros_like(component_confidence),
            )
        return (
            geometry.reshape(*leading_shape, self.max_gap_slots, -1),
            object_confidence.reshape(*leading_shape, self.max_gap_slots),
        )

    def _initial_memory(self, depth_latent, explicit_hidden):
        """初始化或恢复 Gap 时序记忆状态

        两种模式：
          1. 显式恢复：从 MultiGapActorHiddenState 中恢复上一 episode 的状态
             → 用于 episode 内循环隐藏状态延续
          2. 从零初始化：第一次调用或 batch size 变化时创建新张量
             → device/dtype 与 depth_latent 对齐

        状态变量：
          - gap_geometry: [batch, slots, 7] 当前 Gap 几何
          - gap_confidence: [batch, slots] 当前 Gap 置信度
          - previous_depth_latent: [batch, latent_dim] 上一帧深度 latent
          - height_residual: [batch, 21*11] 当前高度残差
          - height_memory_valid: [batch, 1] 高度记忆是否已写入
        """
        # ``_fuse_temporal_gaps`` normalizes both inference and training input
        # to [time, batch, latent]. The batch dimension must be derived here;
        # relying on a caller-local variable made cold-start inference fail
        # before the first belief state could be allocated.
        if depth_latent.ndim < 2:
            raise ValueError(
                "depth_latent must include batch and feature dimensions"
            )
        batch_size = depth_latent.shape[-2]
        if explicit_hidden is not None:
            return (
                explicit_hidden.gap_geometry.squeeze(0).reshape(
                    batch_size, self.max_gap_slots, self.gap_feature_dim
                ),
                explicit_hidden.gap_confidence.squeeze(0),
                explicit_hidden.previous_depth_latent.squeeze(0),
                explicit_hidden.height_residual.squeeze(0),
                explicit_hidden.height_memory_valid.squeeze(0),
            )
        if (
            self._gap_geometry_state is None
            or self._gap_geometry_state.shape[1] != batch_size
        ):
            device, dtype = depth_latent.device, depth_latent.dtype
            self._gap_geometry_state = torch.zeros(
                1, batch_size, self.max_gap_slots * self.gap_feature_dim,
                device=device, dtype=dtype,
            )
            self._gap_confidence_state = torch.zeros(
                1, batch_size, self.max_gap_slots, device=device, dtype=dtype
            )
            self._previous_depth_latent_state = torch.zeros(
                1, batch_size, depth_latent.shape[-1], device=device, dtype=dtype
            )
            self._height_residual_state = torch.zeros(
                1, batch_size, self.height_measurement_grid.shape[0],
                device=device, dtype=dtype,
            )
            self._height_memory_valid_state = torch.zeros(
                1, batch_size, 1, device=device, dtype=dtype
            )
        return (
            self._gap_geometry_state.squeeze(0).reshape(
                batch_size, self.max_gap_slots, self.gap_feature_dim
            ),
            self._gap_confidence_state.squeeze(0),
            self._previous_depth_latent_state.squeeze(0),
            self._height_residual_state.squeeze(0),
            self._height_memory_valid_state.squeeze(0),
        )

    def _append_motion_history(self, motion):
        """Append the latest previous-frame -> current-frame motion.

        The queue is newest-first. It is deployment state, reset together with
        the other TTBE memories, and contains only predicted proprioceptive
        motion. It never stores simulator pose or terrain labels.
        """
        batch_size = motion.shape[0]
        if (
            self._ego_motion_history_state is None
            or self._ego_motion_history_state.shape[1] != batch_size
        ):
            self._ego_motion_history_state = torch.zeros(
                self.camera_motion_history_steps, batch_size, motion.shape[-1],
                device=motion.device, dtype=motion.dtype,
            )
        self._ego_motion_history_state = torch.cat((
            motion.detach().unsqueeze(0),
            self._ego_motion_history_state[:-1],
        ), dim=0)
        return self._ego_motion_history_state

    def _append_temporal_observer_history(self, depth_feature, proprio):
        """Append deployable samples to the Gap2 window.

        Deployment supplies ``[B, F]`` one step at a time. Recurrent PPO
        recomputation supplies padded ``[T, B, F]`` trajectories plus the
        exact flattened window saved at rollout start. Both paths therefore
        evaluate the same observer without simulator-only inputs.
        """
        if depth_feature.ndim == 3:
            time_steps, batch_size = depth_feature.shape[:2]
            explicit = self._active_gap_hidden
            if (
                explicit is not None
                and explicit.temporal_depth_history is not None
            ):
                depth_state = explicit.temporal_depth_history.squeeze(0).reshape(
                    batch_size, self.temporal_gap_history_steps,
                    depth_feature.shape[-1],
                )
                proprio_state = explicit.temporal_proprio_history.squeeze(0).reshape(
                    batch_size, self.temporal_gap_history_steps,
                    proprio.shape[-1],
                )
                valid_state = explicit.temporal_history_valid.squeeze(0).reshape(
                    batch_size, self.temporal_gap_history_steps, 1,
                )
            else:
                depth_state = depth_feature.new_zeros(
                    batch_size, self.temporal_gap_history_steps,
                    depth_feature.shape[-1],
                )
                proprio_state = proprio.new_zeros(
                    batch_size, self.temporal_gap_history_steps,
                    proprio.shape[-1],
                )
                valid_state = depth_feature.new_zeros(
                    batch_size, self.temporal_gap_history_steps, 1,
                )
            masks = self._active_masks
            if masks is None:
                masks = torch.ones(
                    time_steps, batch_size, dtype=torch.bool,
                    device=depth_feature.device,
                )
            else:
                masks = masks.bool()
            depth_histories, proprio_histories, valid_histories = [], [], []
            for step in range(time_steps):
                next_depth = torch.cat((
                    depth_state[:, 1:], depth_feature[step].detach().unsqueeze(1),
                ), dim=1)
                next_proprio = torch.cat((
                    proprio_state[:, 1:], proprio[step].detach().unsqueeze(1),
                ), dim=1)
                next_valid = torch.cat((
                    valid_state[:, 1:],
                    depth_feature.new_ones(batch_size, 1, 1),
                ), dim=1)
                valid_step = masks[step].reshape(batch_size, 1, 1)
                depth_state = torch.where(valid_step, next_depth, depth_state)
                proprio_state = torch.where(
                    valid_step, next_proprio, proprio_state
                )
                valid_state = torch.where(valid_step, next_valid, valid_state)
                depth_histories.append(depth_state)
                proprio_histories.append(proprio_state)
                valid_histories.append(valid_state)
            return (
                torch.stack(depth_histories),
                torch.stack(proprio_histories),
                torch.stack(valid_histories),
            )
        if depth_feature.ndim != 2:
            raise ValueError(
                "temporal observer feature must be [B,F] or [T,B,F]"
            )
        batch_size = depth_feature.shape[0]
        invalid_state = (
            self._temporal_depth_feature_state is None
            or self._temporal_depth_feature_state.shape[0] != batch_size
        )
        if invalid_state:
            self._temporal_depth_feature_state = depth_feature.new_zeros(
                batch_size, self.temporal_gap_history_steps,
                depth_feature.shape[-1],
            )
            self._temporal_proprio_state = proprio.new_zeros(
                batch_size, self.temporal_gap_history_steps,
                proprio.shape[-1],
            )
            self._temporal_history_valid_state = depth_feature.new_zeros(
                batch_size, self.temporal_gap_history_steps, 1
            )
        self._temporal_depth_feature_state = torch.cat((
            self._temporal_depth_feature_state[:, 1:],
            depth_feature.detach().unsqueeze(1),
        ), dim=1)
        self._temporal_proprio_state = torch.cat((
            self._temporal_proprio_state[:, 1:],
            proprio.detach().unsqueeze(1),
        ), dim=1)
        self._temporal_history_valid_state = torch.cat((
            self._temporal_history_valid_state[:, 1:],
            depth_feature.new_ones(batch_size, 1, 1),
        ), dim=1)
        return (
            self._temporal_depth_feature_state,
            self._temporal_proprio_state,
            self._temporal_history_valid_state,
        )

    @staticmethod
    def _compose_motion_history(history, age_steps):
        """Compose capture-to-current 6-DoF deltas from a newest-first queue.

        Each stored planar delta is expressed in its own previous yaw frame.
        The composition rotates newer translations into the capture frame,
        unlike the former ``current_delta * camera_age`` approximation.
        """
        age = age_steps.reshape(-1).clamp(0.0, float(history.shape[0]))
        batch_size = history.shape[1]
        result = torch.zeros(
            batch_size, history.shape[-1], device=history.device,
            dtype=history.dtype,
        )
        # Compose oldest -> newest. A fractional oldest step supplies the
        # continuous camera-age interpolation used by the existing pipeline.
        for index in reversed(range(history.shape[0])):
            weight = (age - float(index)).clamp(0.0, 1.0)
            delta = history[index] * weight.unsqueeze(-1)
            cos_yaw = torch.cos(result[:, 5])
            sin_yaw = torch.sin(result[:, 5])
            result[:, 0] = result[:, 0] + (
                cos_yaw * delta[:, 0] - sin_yaw * delta[:, 1]
            )
            result[:, 1] = result[:, 1] + (
                sin_yaw * delta[:, 0] + cos_yaw * delta[:, 1]
            )
            result[:, 2:5] = result[:, 2:5] + delta[:, 2:5]
            result[:, 5] = result[:, 5] + delta[:, 5]
        return result

    def _fuse_temporal_gaps(
        self, depth_latent, estimator_latent, terrain_detail_latent=None,
        spatial_height_prediction=None, spatial_gap_prediction=None,
        interval_gap_prediction=None, temporal_gap_prediction=None,
    ):
        """融合时序 Gap 记忆：核心前向循环

        这是策略的核心数据处理循环，按控制步处理：
          1. 解码当前视觉 Gap 检测
          2. 解码当前视觉高度检测
          3. 估计 ego-motion（学习式/运动学/命令式）
          4. 传播上一帧记忆（几何 + 高度）
          5. 退役已跨越的 Gap
          6. 关联视觉候选与持久记忆
          7. 计算可靠性门控
          8. 融合生成 terrain_latent

        返回：
          - terrain_latent: [T, batch, latent_dim] 地形潜在表示
            → 替换 actor 观测中的 depth_latent 槽位，维度不变
        """
        depth_seq, squeezed = self._as_sequence(depth_latent)
        estimator_seq, _ = self._as_sequence(estimator_latent)
        if terrain_detail_latent is None:
            terrain_detail_seq = torch.zeros_like(depth_seq)
        else:
            terrain_detail_seq, _ = self._as_sequence(terrain_detail_latent)
        visual_gap, visual_confidence = self._decode_visual_gaps(
            depth_seq, spatial_gap_prediction=spatial_gap_prediction
        )
        if spatial_height_prediction is None:
            visual_height_depth = F.softplus(self.visual_height_head(depth_seq))
            visual_height_confidence_logits = (
                self.visual_height_confidence_head(depth_seq)
            )
        else:
            # Spatial height predictions have an extra channel dimension, so
            # the generic 2-D step/3-D sequence heuristic cannot distinguish
            # [B,2,231] from [T,B,231]. Follow the depth input's known mode.
            spatial_seq = (
                spatial_height_prediction.unsqueeze(0)
                if squeezed else spatial_height_prediction
            )
            visual_height_confidence_logits = spatial_seq[..., 0, :]
            visual_height_depth = F.softplus(spatial_seq[..., 1, :])
        visual_height_confidence = torch.sigmoid(
            visual_height_confidence_logits
        )
        visual_height_active = (
            visual_height_confidence
            > self.visual_height_confidence_threshold
        )
        if (
            self.use_spatial_visual_height_row_bridge
            and self.visual_height_min_row_run == 2
        ):
            row_active = visual_height_active.reshape(
                *visual_height_active.shape[:-1], 21, 11
            ).any(dim=-1)
            left_neighbor = F.pad(row_active[..., :-1], (1, 0))
            right_neighbor = F.pad(row_active[..., 1:], (0, 1))
            row_active = row_active & (left_neighbor | right_neighbor)
            visual_height_active = row_active.unsqueeze(-1).expand(
                *row_active.shape, 11
            ).flatten(start_dim=-2)
        height_grid_x = self.height_measurement_grid[:, 0].to(
            device=visual_height_active.device
        )
        visual_height_active = visual_height_active & (
            height_grid_x >= self.visual_height_write_min_x
        )
        visual_height_residual = (
            visual_height_active.to(visual_height_depth.dtype)
            * visual_height_depth
        )
        if self.visual_height_near_dilation_rows > 0:
            height_profile = visual_height_residual.reshape(
                *visual_height_residual.shape[:-1], 21, 11
            )
            # The row detector's far edge is well calibrated, while its near
            # edge is systematically 1--2 rows late in closed-loop audits.
            # Extend only toward the robot; do not move the far edge or invent
            # a disconnected component.
            dilated_profile = height_profile
            for offset in range(1, self.visual_height_near_dilation_rows + 1):
                shifted = F.pad(
                    height_profile[..., offset:, :],
                    (0, 0, 0, offset),
                )
                dilated_profile = torch.maximum(dilated_profile, shifted)
            visual_height_residual = dilated_profile.flatten(start_dim=-2)
        if interval_gap_prediction is not None:
            interval_seq = (
                interval_gap_prediction.unsqueeze(0)
                if squeezed else interval_gap_prediction
            )
            # Legacy checkpoints emit [T,B,4]; the multi-object detector emits
            # [T,B,S,4]. Normalize both to an explicit candidate dimension.
            multi_interval = interval_seq.ndim == 4
            interval_values = (
                interval_seq if multi_interval else interval_seq.unsqueeze(-2)
            )
            interval_near = -0.5 + 3.0 * torch.sigmoid(
                interval_values[..., 1]
            ) + self.visual_gap_interval_near_offset
            interval_width = 0.2 + 0.7 * torch.sigmoid(
                interval_values[..., 2]
            ) + self.visual_gap_interval_width_offset
            if self.visual_gap_interval_min_width is not None:
                interval_width = interval_width.clamp_min(
                    self.visual_gap_interval_min_width
                )
            if self.visual_gap_interval_max_width is not None:
                interval_width = interval_width.clamp_max(
                    self.visual_gap_interval_max_width
                )
            interval_far = interval_near + interval_width
            if self.visual_gap_interval_memory_min_width is not None:
                # Closed-loop calibration shows that the far edge is much
                # better localized than the near edge. Preserve that far
                # anchor and extend only an under-width interval toward the
                # robot; do not delay the far edge as a width offset would.
                interval_width = interval_width.clamp_min(
                    self.visual_gap_interval_memory_min_width
                )
                interval_near = interval_far - interval_width
            interval_depth = F.softplus(interval_values[..., 3])
            direct_geometry = torch.zeros(
                *interval_values.shape[:-2], self.max_gap_slots,
                self.gap_feature_dim,
                device=interval_values.device, dtype=interval_values.dtype,
            )
            slot_count = interval_values.shape[-2]
            direct_geometry[..., :slot_count, 0] = interval_near
            direct_geometry[..., :slot_count, 2] = interval_far
            direct_geometry[..., :slot_count, 4] = interval_width
            direct_geometry[..., :slot_count, 5] = interval_depth
            direct_confidence = torch.zeros(
                *interval_values.shape[:-2], self.max_gap_slots,
                device=interval_values.device, dtype=interval_values.dtype,
            )
            direct_confidence[..., :slot_count] = torch.sigmoid(
                interval_values[..., 0]
            )
            visual_gap = direct_geometry
            visual_confidence = direct_confidence
        elif (
            spatial_gap_prediction is None
            and self.use_height_profile_gap_objects
        ):
            visual_gap, visual_confidence = self.height_profile_to_gap_objects(
                visual_height_residual, visual_height_confidence
            )
        ego_distribution = self.ego_motion_head(estimator_seq)
        learned_ego_motion = ego_distribution[..., :6]
        ego_motion = learned_ego_motion.clone()
        ego_motion[..., 0] = (
            ego_motion[..., 0] * self.learned_ego_motion_forward_scale
        )
        ego_motion_log_variance = ego_distribution[..., 6:].clamp(-10.0, 5.0)
        motion_uncertainty = torch.exp(0.5 * ego_motion_log_variance)
        contact_probability = torch.sigmoid(
            self.contact_state_head(estimator_seq)
        )
        base_height = F.softplus(self.base_height_head(estimator_seq))
        visual_height_baseline = (
            base_height + self.height_measurements_offset
        ).clamp(-1.0, 1.0) * self.height_measurements_scale
        visual_height_measurements = (
            visual_height_baseline + visual_height_residual
        ).clamp(-self.height_measurements_scale, self.height_measurements_scale)
        active_observations, _ = self._as_sequence(
            self._active_observations
        )
        gravity = active_observations[..., self._gravity_obs_slice]
        angular_velocity = (
            active_observations[..., self._ang_vel_obs_slice]
            / self.ang_vel_obs_scale
        )
        pitch = torch.asin(gravity[..., 0].clamp(-1.0, 1.0))
        roll = torch.atan2(-gravity[..., 1], -gravity[..., 2])
        if self.use_kinematic_ego_motion or self.use_command_ego_motion:
            estimated_velocity, _ = self._as_sequence(
                self.get_estimated_state()
            )
            sin_roll, cos_roll = torch.sin(roll), torch.cos(roll)
            sin_pitch, cos_pitch = torch.sin(pitch), torch.cos(pitch)
            if self.use_command_ego_motion:
                commands = active_observations[..., self._commands_obs_slice]
                velocity_yaw_x = commands[..., 0] / self.command_obs_scale_x
                velocity_yaw_y = commands[..., 1] / self.command_obs_scale_y
                vertical_velocity = torch.zeros_like(velocity_yaw_x)
            else:
                velocity_yaw_x = (
                    cos_pitch * estimated_velocity[..., 0]
                    + sin_pitch * (
                        sin_roll * estimated_velocity[..., 1]
                        + cos_roll * estimated_velocity[..., 2]
                    )
                )
                velocity_yaw_y = (
                    cos_roll * estimated_velocity[..., 1]
                    - sin_roll * estimated_velocity[..., 2]
                )
                vertical_velocity = estimated_velocity[..., 2]
            yaw_rate = (
                sin_roll * angular_velocity[..., 1]
                + cos_roll * angular_velocity[..., 2]
            ) / cos_pitch.clamp_min(0.1)
            kinematic_motion = torch.zeros_like(ego_motion)
            kinematic_motion[..., 0] = velocity_yaw_x * self.control_dt
            kinematic_motion[..., 0] = (
                kinematic_motion[..., 0]
                * self.kinematic_ego_motion_forward_scale
            )
            kinematic_motion[..., 1] = velocity_yaw_y * self.control_dt
            kinematic_motion[..., 2] = vertical_velocity * self.control_dt
            kinematic_motion[..., 5] = yaw_rate * self.control_dt
            ego_motion = kinematic_motion
        dynamic_latent = self.dynamic_gate_encoder(estimator_seq)
        audit_enabled = any(
            enabled
            for name, enabled in self._module_audit_options.items()
            if name not in ("belief_shuffle", "dynamics_shuffle")
        )
        if audit_enabled and depth_seq.shape[0] != 1:
            raise RuntimeError("Module-audit overrides only support step-wise inference")

        propagation_motion = ego_motion
        if self._module_audit_options["oracle_motion"]:
            oracle_motion = self._module_audit_tensor(
                "ego_motion_gt", ego_motion[0]
            ).unsqueeze(0)
            if oracle_motion.shape != ego_motion.shape:
                raise RuntimeError(
                    "Oracle ego motion shape does not match the policy prediction: "
                    f"{oracle_motion.shape} != {ego_motion.shape}"
                )
            propagation_motion = oracle_motion

        (
            memory_gap, memory_confidence, previous_depth_latent,
            memory_height_residual, height_memory_valid,
        ) = self._initial_memory(depth_seq, self._active_gap_hidden)
        outputs = {
            key: [] for key in (
                "ego_motion", "ego_motion_log_variance", "ego_motion_features",
                "learned_ego_motion",
                "propagation_ego_motion",
                "motion_uncertainty", "contact_probability", "base_height",
                "visual_gap", "visual_confidence", "raw_visual_confidence",
                "propagated_gap", "propagated_confidence",
                "propagated_gap_course_index", "depth_quality",
                "depth_is_new", "depth_frame_age", "reliability_gate",
                "learned_reliability_gate",
                "reliability_gate_features", "aligned_visual_gap",
                "temporal_reprojection_delta", "reprojected_visual_gap",
                "temporal_gap_geometry", "temporal_gap_confidence",
                "base_visual_write_mask", "memory_valid_mask",
                "fused_gap", "fused_confidence",
                "actor_gap", "actor_confidence", "actor_gate",
                "structured_terrain_latent", "depth_terrain_residual",
                "synthetic_height_measurements", "analytic_terrain_latent",
                "visual_height_measurements", "visual_height_residual",
                "visual_height_depth", "visual_height_confidence_logits",
                "visual_height_confidence",
                "memory_height_residual", "fused_height_residual",
                "height_memory_valid", "depth_latent_change_max",
                "observed_new_frame", "gap_course_index",
                "retired_gap_count", "matched_translation_dynamics_safe",
                "gap_retirement_event_valid",
                "gap_track_state", "matched_translation_applied",
            )
        }
        terrain_latents = []

        teacher_force_mask = None
        if self._terrain_teacher_forcing is not None:
            probability = self._terrain_teacher_forcing_probability
            if probability >= 1.0:
                teacher_force_mask = torch.ones(
                    depth_seq.shape[:2],
                    dtype=torch.bool,
                    device=depth_seq.device,
                )
            elif probability > 0.0:
                teacher_force_mask = (
                    torch.rand(depth_seq.shape[:2], device=depth_seq.device)
                    < probability
                )

        for step in range(depth_seq.shape[0]):
            motion_history = self._append_motion_history(
                propagation_motion[step]
            )
            propagated_gap = self.propagate_gap_geometry(
                memory_gap, propagation_motion[step]
            )
            propagated_confidence = self.decay_gap_confidence(
                memory_confidence
            )
            contact_count = (
                contact_probability[step] >= 0.5
            ).sum(dim=-1)
            stable_contact = (
                contact_count
                >= self.matched_gap_translation_min_contact_feet
            )
            stable_attitude = (
                torch.abs(pitch[step])
                <= self.matched_gap_translation_max_abs_pitch
            )
            angular_speed = torch.linalg.vector_norm(
                angular_velocity[step], dim=-1
            )
            stable_rotation = (
                angular_speed <= self.matched_gap_translation_max_ang_vel
            )
            translation_dynamics_safe = (
                stable_contact & stable_attitude & stable_rotation
            )
            retirement_event_valid = (
                (contact_count <= self.gap_retire_max_contact_feet)
                & (torch.abs(roll[step]) <= self.gap_retire_max_abs_roll)
                & (torch.abs(pitch[step]) <= self.gap_retire_max_abs_pitch)
                & (angular_speed <= self.gap_retire_max_ang_vel)
            )
            # Retire before visual association. The immutable tombstone then
            # survives the same camera frame, while Gap 2 moves from local
            # actor slot 1 to slot 0 without changing course identity.
            propagated_gap, propagated_confidence, retired_this_step = (
                self.retire_passed_gap_objects(
                    propagated_gap,
                    propagated_confidence,
                    previous_geometry=memory_gap,
                    previous_confidence=memory_confidence,
                    retirement_event_mask=retirement_event_valid,
                )
            )
            memory_height_residual = self.propagate_height_profile(
                memory_height_residual, propagation_motion[step]
            )
            latent_change = torch.abs(
                depth_seq[step] - previous_depth_latent
            )
            observed_new_frame = (
                latent_change.amax(dim=-1, keepdim=True)
                > self.depth_change_threshold
            )
            has_previous_depth = (
                previous_depth_latent.abs().amax(dim=-1, keepdim=True) > 0.0
            )
            quality_raw = self.depth_quality_head(torch.cat((
                depth_seq[step], latent_change, estimator_seq[step]
            ), dim=-1))
            depth_quality = torch.sigmoid(quality_raw[..., :6])
            depth_is_new = torch.sigmoid(quality_raw[..., 6:7])
            depth_frame_age = F.softplus(quality_raw[..., 7:8])
            age_steps = depth_frame_age / self.control_dt
            if self.visual_gap_frame_age > 0.0:
                age_steps = torch.full_like(
                    depth_frame_age,
                    self.visual_gap_frame_age / self.control_dt,
                )
            if self.use_height_profile_gap_objects:
                age_steps = torch.full_like(
                    depth_frame_age,
                    self.visual_height_frame_age / self.control_dt,
                )
            if self.use_temporal_camera_motion_compensation:
                capture_to_current_motion = self._compose_motion_history(
                    motion_history, age_steps
                )
            else:
                capture_to_current_motion = (
                    propagation_motion[step] * age_steps
                )
            current_aligned_visual_gap = self.propagate_gap_geometry(
                visual_gap[step], capture_to_current_motion
            )
            effective_visual_confidence = visual_confidence[step]
            temporal_geometry = torch.zeros_like(
                current_aligned_visual_gap[..., 0, :]
            )
            temporal_confidence = torch.zeros_like(
                effective_visual_confidence[..., 0]
            )
            temporal_rank_mask = torch.zeros_like(
                effective_visual_confidence, dtype=torch.bool
            )
            temporal_refresh_geometry = torch.zeros_like(
                current_aligned_visual_gap
            )
            temporal_refresh_confidence = torch.zeros_like(
                effective_visual_confidence
            )
            if temporal_gap_prediction is not None:
                temporal_geometry = temporal_gap_prediction[0][step]
                temporal_confidence = temporal_gap_prediction[1][step]
                retired_before_write = (
                    propagated_confidence <= -1.5
                ).sum(dim=-1)
                if temporal_geometry.ndim == current_aligned_visual_gap.ndim:
                    # Multi-slot observer outputs immutable physical course
                    # IDs. Convert them to the tracker's shifted local slots
                    # after each retirement tombstone.
                    local_rank = torch.arange(
                        self.max_gap_slots,
                        device=retired_before_write.device,
                    ).expand(*retired_before_write.shape, self.max_gap_slots)
                    course_id = retired_before_write.unsqueeze(-1) + local_rank
                    gather_id = course_id.clamp(
                        max=self.temporal_gap_course_slots - 1
                    )
                    temporal_refresh_geometry = torch.gather(
                        temporal_geometry,
                        -2,
                        gather_id.unsqueeze(-1).expand(
                            *gather_id.shape, self.gap_feature_dim
                        ),
                    )
                    temporal_refresh_confidence = torch.gather(
                        temporal_confidence, -1, gather_id
                    )
                    temporal_rank_mask = (
                        (course_id < self.temporal_gap_course_slots)
                        & (
                            temporal_refresh_confidence
                            >= self.temporal_gap_confidence_threshold
                        )
                    )
                else:
                    # Backward-compatible P2 observer: physical course Gap2.
                    temporal_rank = (1 - retired_before_write).clamp(
                        min=0, max=self.max_gap_slots - 1
                    )
                    temporal_available = (
                        (retired_before_write <= 1)
                        & (
                            temporal_confidence
                            >= self.temporal_gap_confidence_threshold
                        )
                    )
                    temporal_rank_mask = F.one_hot(
                        temporal_rank, num_classes=self.max_gap_slots
                    ).bool() & temporal_available.unsqueeze(-1)
                    temporal_refresh_geometry = (
                        temporal_geometry.unsqueeze(-2).expand_as(
                            current_aligned_visual_gap
                        )
                    )
                    temporal_refresh_confidence = (
                        temporal_confidence.unsqueeze(-1).expand_as(
                            effective_visual_confidence
                        )
                    )
                current_aligned_visual_gap = torch.where(
                    temporal_rank_mask.unsqueeze(-1),
                    temporal_refresh_geometry,
                    current_aligned_visual_gap,
                )
                effective_visual_confidence = torch.where(
                    temporal_rank_mask,
                    temporal_refresh_confidence,
                    effective_visual_confidence,
                )
            height_age_steps = age_steps
            if self.visual_height_frame_age > 0.0:
                height_age_steps = torch.full_like(
                    depth_frame_age,
                    self.visual_height_frame_age / self.control_dt,
                )
            current_aligned_visual_height = self.propagate_height_profile(
                visual_height_residual[step],
                propagation_motion[step] * height_age_steps,
            )
            # Do not bootstrap memory from the first delivered image.  The
            # camera latency queue can still contain the preceding episode's
            # final image after an environment reset, so an unconditional
            # first write is precisely how a passed Gap can reappear as the
            # next Gap.  Cache that image only as the freshness reference and
            # wait for a deterministic pixel/latent change before writing.
            observed_new_height_frame = observed_new_frame & has_previous_depth
            has_visual_height = (
                current_aligned_visual_height.reshape(
                    current_aligned_visual_height.shape[0], 21, 11
                ).amax(dim=(-2, -1), keepdim=True).reshape(-1, 1) > 0.0
            )
            # The row head predicts the complete current teacher scan, not an
            # object delta. A reliable new frame therefore replaces the old
            # raster and explicitly retires passed Gap 1; repeated or empty
            # frames only propagate memory. A permanent union was the exact
            # mechanism that let historical false positives fill the scan.
            should_refresh_height = observed_new_height_frame & has_visual_height
            fused_height_residual = torch.where(
                should_refresh_height,
                current_aligned_visual_height,
                memory_height_residual,
            )
            fused_height_memory_valid = torch.maximum(
                height_memory_valid,
                observed_new_height_frame.to(height_memory_valid.dtype),
            )
            fused_height_residual = torch.where(
                fused_height_memory_valid.bool(),
                fused_height_residual,
                torch.zeros_like(fused_height_residual),
            )
            if self.use_regular_gap_prior:
                fused_height_residual = self.complete_regular_gap_profile(
                    fused_height_residual
                )
            plausible_visual_gap = (
                (
                    current_aligned_visual_gap[..., 0]
                    >= self.visual_gap_write_min_near_x
                )
                & (
                    current_aligned_visual_gap[..., 0]
                    <= self.visual_gap_write_max_near_x
                )
                & (
                    current_aligned_visual_gap[..., 2]
                    > current_aligned_visual_gap[..., 0]
                )
                & (
                    torch.abs(
                        (
                            current_aligned_visual_gap[..., 2]
                            - current_aligned_visual_gap[..., 0]
                        )
                        - current_aligned_visual_gap[..., 4]
                    ) < 0.35
                )
            )

            shared_gate = torch.cat((
                depth_quality,
                depth_is_new,
                depth_frame_age,
                ego_motion[step],
                contact_probability[step],
                base_height[step],
                motion_uncertainty[step],
                dynamic_latent[step],
            ), dim=-1).unsqueeze(-2).expand(-1, self.max_gap_slots, -1)
            gate_input = torch.cat((
                current_aligned_visual_gap,
                propagated_gap,
                effective_visual_confidence.unsqueeze(-1),
                propagated_confidence.unsqueeze(-1),
                shared_gate,
            ), dim=-1)
            gate = torch.sigmoid(self.reliability_gate(gate_input).squeeze(-1))
            reprojection_delta = 0.75 * torch.tanh(
                self.temporal_gap_reprojection_head(gate_input)
            )
            if not self.use_temporal_gap_reprojection:
                reprojection_delta = torch.zeros_like(reprojection_delta)
            reprojected_visual_gap = current_aligned_visual_gap.clone()
            reprojected_visual_gap[..., 0] = (
                reprojected_visual_gap[..., 0] + reprojection_delta[..., 0]
            )
            reprojected_visual_gap[..., 2] = torch.maximum(
                reprojected_visual_gap[..., 0] + 0.20,
                reprojected_visual_gap[..., 2] + reprojection_delta[..., 1],
            )
            reprojected_visual_gap[..., 4] = (
                reprojected_visual_gap[..., 2] - reprojected_visual_gap[..., 0]
            )
            has_memory = propagated_confidence > self.memory_valid_threshold
            effective_gate = torch.where(has_memory, gate, torch.ones_like(gate))
            association_write_mask = None
            observed_new_gap_frame = observed_new_frame.expand(
                -1, self.max_gap_slots
            )

            if self.stale_safe_by_depth_change:
                # Camera pixels are exactly repeated between 10 Hz refreshes.
                # The deterministic encoder therefore provides a real frame
                # change signal, unlike the former learned depth_is_new head.
                # A new image is not sufficient evidence by itself: replacing
                # a valid memory slot with a low-confidence visual negative
                # would erase an upcoming Gap. Preserve that slot until the
                # detector is confident enough to write or its propagated far
                # edge is retired below.
                should_write = (
                    observed_new_gap_frame
                    & has_previous_depth.expand(-1, self.max_gap_slots)
                    & (
                        (
                            temporal_rank_mask
                            & (
                                effective_visual_confidence
                                >= self.temporal_gap_confidence_threshold
                            )
                        )
                        | (
                            (~temporal_rank_mask)
                            & (
                                effective_visual_confidence
                                > self.analytic_gap_confidence_threshold
                            )
                        )
                    )
                    & plausible_visual_gap
                )
                base_visual_write_mask = should_write
                if self.use_reliability_write_gate:
                    # Initial course identities remain governed by the two
                    # independent-frame confirmation rule.  For an existing
                    # memory object, the learned gate rejects a new visual
                    # frame unless it is predicted to improve geometry.
                    should_write = should_write & (
                        (~has_memory)
                        | (gate >= self.reliability_write_gate_threshold)
                    )
                effective_gate = should_write.to(effective_gate.dtype)
                association_write_mask = should_write
            else:
                base_visual_write_mask = torch.zeros_like(
                    observed_new_gap_frame, dtype=torch.bool
                )

            if audit_enabled:
                is_new = self._module_audit_tensor(
                    "depth_is_new", depth_is_new[step]
                ).bool().reshape(-1, 1).expand(-1, self.max_gap_slots)
                if self._module_audit_options["visual_only"]:
                    effective_gate = torch.ones_like(effective_gate)
                elif self._module_audit_options["memory_only"]:
                    should_write = is_new | (~has_memory)
                    effective_gate = should_write.to(effective_gate.dtype)
                    # Explicit memory-only audit supersedes the deployable
                    # stale-safe association mask installed above.
                    association_write_mask = None
                elif self._module_audit_options["stale_safe"]:
                    should_write = (
                        is_new
                        & (
                        effective_visual_confidence
                            > self.analytic_gap_confidence_threshold
                        )
                        & plausible_visual_gap
                    )
                    effective_gate = should_write.to(effective_gate.dtype)
                    association_write_mask = should_write

                if self._module_audit_options["oracle_gap"]:
                    oracle_gap = self._module_audit_tensor(
                        "gap_geometry_gt", visual_gap[step]
                    )
                    oracle_valid = self._module_audit_tensor(
                        "gap_valid_gt", visual_confidence[step]
                    ).bool()
                    oracle_future = self._module_audit_tensor(
                        "gap_future_gt", visual_confidence[step]
                    ).bool()
                    oracle_active = oracle_valid & oracle_future
                    # An ideal new camera frame writes exact future geometry;
                    # stale control steps exclusively propagate that memory.
                    visual_for_fusion = torch.where(
                        oracle_active.unsqueeze(-1),
                        oracle_gap,
                        torch.zeros_like(oracle_gap),
                    )
                    visual_confidence_for_fusion = oracle_active.to(
                        visual_confidence.dtype
                    )
                    should_write = is_new | (~has_memory)
                    effective_gate = should_write.to(effective_gate.dtype)
                    # Oracle slots already carry stable simulator identities.
                    # Do not let the deployable detector's confidence mask,
                    # installed above by stale-safe mode, suppress GT Gap 2/3.
                    association_write_mask = None
                else:
                    visual_for_fusion = reprojected_visual_gap
                    visual_confidence_for_fusion = visual_confidence[step]
            else:
                visual_for_fusion = reprojected_visual_gap
                visual_confidence_for_fusion = effective_visual_confidence

            if association_write_mask is not None:
                # Once Gap1 has been retired, the robot is in the visual
                # degradation phase this compact task was designed to test.
                # Do not let a short-platform landing frame overwrite the
                # Gap2 geometry anchored before takeoff; propagate it using
                # proprioception until the second jump instead.
                has_retired_course_gap = (
                    propagated_confidence <= -1.5
                ).any(dim=-1)
                translation_update_mask = translation_dynamics_safe.unsqueeze(
                    -1
                ).expand(-1, self.max_gap_slots)
                translation_update_mask = translation_update_mask & (
                    ~has_retired_course_gap.unsqueeze(-1)
                )
                (
                    fused_gap,
                    fused_confidence,
                    associated_write,
                ) = self.associate_gap_candidates(
                    propagated_gap,
                    propagated_confidence,
                    visual_for_fusion,
                    visual_confidence_for_fusion,
                    association_write_mask,
                    translation_update_mask=translation_update_mask,
                    visual_frame_mask=(
                        observed_new_gap_frame[..., 0]
                        & has_previous_depth[..., 0]
                    ),
                )
                effective_gate = associated_write.to(effective_gate.dtype)
                matched_translation_applied = (
                    self._latest_matched_translation_applied
                )
            else:
                fused_gap = (
                    effective_gate.unsqueeze(-1) * visual_for_fusion
                    + (1.0 - effective_gate).unsqueeze(-1) * propagated_gap
                )
                fused_confidence = (
                    effective_gate * visual_confidence_for_fusion
                    + (1.0 - effective_gate) * propagated_confidence
                )
                matched_translation_applied = torch.zeros_like(
                    propagated_confidence, dtype=torch.bool
                )

            # Once the physical Gap2 identity exists, the temporal observer is
            # already predicting its geometry in the current frame at every
            # control step.  Refresh that geometry directly instead of
            # re-propagating an older anchor or applying the single-frame
            # dynamics freeze. Identity creation/retirement still belongs to
            # the audited tracker and still requires independent camera frames.
            if temporal_gap_prediction is not None:
                temporal_refresh = (
                    temporal_rank_mask & has_memory & plausible_visual_gap
                )
                fused_gap = torch.where(
                    temporal_refresh.unsqueeze(-1),
                    temporal_refresh_geometry, fused_gap,
                )
                fused_confidence = torch.where(
                    temporal_refresh,
                    torch.maximum(
                        fused_confidence,
                        temporal_refresh_confidence,
                    ),
                    fused_confidence,
                )

            # A negative tombstone consumes exactly one configured course
            # identity, so the prior can fill a missing Gap 2 but can never
            # refill Gap 1 as Gap 3/4.
            if self.use_regular_gap_prior:
                fused_gap, fused_confidence = self.complete_regular_gap_objects(
                    fused_gap, fused_confidence
                )

            if self._module_audit_options["oracle_gap"]:
                # A passed slot must not remain an actor input just because
                # confidence decays slowly.  The oracle future mask provides
                # an unambiguous cleanup signal for this diagnostic.
                fused_gap = torch.where(
                    oracle_active.unsqueeze(-1), fused_gap, torch.zeros_like(fused_gap)
                )
                fused_confidence = torch.where(
                    oracle_active, fused_confidence, torch.zeros_like(fused_confidence)
                )

            if self._active_masks is not None:
                valid_step = self._active_masks[step].unsqueeze(-1)
                fused_gap = torch.where(
                    valid_step.unsqueeze(-1), fused_gap, memory_gap
                )
                fused_confidence = torch.where(
                    valid_step, fused_confidence, memory_confidence
                )

            actor_gap = fused_gap
            # Internal negative confidence is lifecycle metadata, never an
            # actor feature or a probability exposed to auxiliary losses.
            actor_confidence = fused_confidence.clamp_min(0.0)
            actor_gate = effective_gate
            retired_gap_count = (fused_confidence <= -1.5).sum(
                dim=-1, keepdim=True
            )
            active_course_slot = actor_confidence > self.memory_valid_threshold
            active_rank = torch.cumsum(
                active_course_slot.to(torch.long), dim=-1
            ) - 1
            gap_course_index = torch.where(
                active_course_slot,
                active_rank + retired_gap_count,
                torch.full_like(active_rank, -1),
            )
            propagated_active = (
                propagated_confidence > self.memory_valid_threshold
            )
            propagated_rank = torch.cumsum(
                propagated_active.long(), dim=-1
            ) - 1
            propagated_course_index = torch.where(
                propagated_active,
                propagated_rank + (propagated_confidence <= -1.5).long().sum(
                    dim=-1, keepdim=True
                ),
                torch.full_like(propagated_rank, -1),
            )
            gap_track_state = torch.zeros_like(gap_course_index)
            gap_track_state = torch.where(
                (fused_confidence < 0.0) & (fused_confidence > -1.5),
                torch.ones_like(gap_track_state), gap_track_state,
            )
            measured = active_course_slot
            prior = measured & self.use_regular_gap_prior & torch.isclose(
                fused_confidence,
                torch.full_like(
                    fused_confidence, self.regular_gap_prior_confidence
                ),
                atol=1.0e-6, rtol=0.0,
            )
            gap_track_state = torch.where(
                measured, torch.full_like(gap_track_state, 2), gap_track_state
            )
            gap_track_state = torch.where(
                prior, torch.full_like(gap_track_state, 3), gap_track_state
            )
            gap_track_state = torch.where(
                fused_confidence <= -1.5,
                torch.full_like(gap_track_state, 4), gap_track_state,
            )
            terrain_base_height = base_height[step]
            if self._module_audit_options["oracle_base_height"]:
                terrain_base_height = self._module_audit_tensor(
                    "base_height_gt", terrain_base_height
                )
            if teacher_force_mask is not None:
                gt_gap = self._teacher_forcing_tensor(
                    "gap_geometry_gt", fused_gap
                )[step]
                gt_active = (
                    self._teacher_forcing_tensor(
                        "gap_valid_gt", fused_confidence
                    )[step].bool()
                    & self._teacher_forcing_tensor(
                        "gap_future_gt", fused_confidence
                    )[step].bool()
                )
                gt_gap = torch.where(
                    gt_active.unsqueeze(-1), gt_gap, torch.zeros_like(gt_gap)
                )
                force_step = teacher_force_mask[step].unsqueeze(-1)
                actor_gap = torch.where(
                    force_step.unsqueeze(-1), gt_gap, actor_gap
                )
                actor_confidence = torch.where(
                    force_step,
                    gt_active.to(actor_confidence.dtype),
                    actor_confidence,
                )
                actor_gate = torch.where(
                    force_step,
                    gt_active.to(actor_gate.dtype),
                    actor_gate,
                )

            terrain_input = torch.cat((
                actor_gap,
                actor_confidence.unsqueeze(-1),
                actor_gate.unsqueeze(-1),
            ), dim=-1).flatten(-2)
            robot_state_context = torch.cat((
                contact_probability[step],
                base_height[step],
                motion_uncertainty[step],
            ), dim=-1)
            terrain_input = torch.cat(
                (terrain_input, robot_state_context), dim=-1
            )
            if self.use_analytic_height_bridge:
                structured_terrain_latent = torch.zeros_like(depth_seq[step])
                depth_terrain_residual = torch.zeros_like(depth_seq[step])
                terrain_latent_step = structured_terrain_latent
            else:
                structured_terrain_latent = self.fused_terrain_encoder(
                    terrain_input
                )
                depth_terrain_residual = self.terrain_depth_residual(torch.cat((
                    depth_seq[step], structured_terrain_latent
                ), dim=-1)) + terrain_detail_seq[step]
                terrain_latent_step = (
                    structured_terrain_latent + depth_terrain_residual
                )
            synthetic_height_measurements = self.reconstruct_height_measurements(
                actor_gap, actor_confidence, terrain_base_height
            )
            analytic_terrain_latent = self.analytic_height_encoder(
                synthetic_height_measurements
            )
            if (
                self.use_visual_height_bridge
                and not self.use_height_profile_gap_objects
            ):
                fused_visual_height_measurements = (
                    visual_height_baseline[step] + fused_height_residual
                ).clamp(
                    -self.height_measurements_scale,
                    self.height_measurements_scale,
                )
                analytic_terrain_latent = self.analytic_height_encoder(
                    fused_visual_height_measurements
                )
            if self.use_analytic_height_bridge:
                terrain_latent_step = analytic_terrain_latent
                if self.use_analytic_terrain_residual:
                    # Optional detail correction for a checkpoint trained by
                    # the explicit --train_terrain_residual stage. Older
                    # checkpoints may contain non-zero dormant residual
                    # weights, so enabling this implicitly is not compatible.
                    depth_terrain_residual = self.terrain_depth_residual(
                        torch.cat(
                            (depth_seq[step], analytic_terrain_latent), dim=-1
                        )
                    ) + terrain_detail_seq[step]
                    terrain_latent_step = (
                        analytic_terrain_latent + depth_terrain_residual
                    )
            if self._module_audit_options["oracle_terrain_latent"]:
                terrain_latent_step = self._module_audit_tensor(
                    "terrain_latent_gt", terrain_latent_step
                )
            terrain_latents.append(terrain_latent_step)

            values = (
                ego_motion[step], ego_motion_log_variance[step], estimator_seq[step],
                learned_ego_motion[step],
                propagation_motion[step],
                motion_uncertainty[step], contact_probability[step],
                base_height[step], visual_gap[step], effective_visual_confidence,
                visual_confidence[step],
                propagated_gap, propagated_confidence,
                propagated_course_index, depth_quality,
                depth_is_new, depth_frame_age, effective_gate, gate,
                gate_input, current_aligned_visual_gap, reprojection_delta,
                reprojected_visual_gap,
                temporal_geometry, temporal_confidence,
                base_visual_write_mask.to(depth_seq.dtype),
                has_memory.to(depth_seq.dtype), fused_gap,
                actor_confidence, actor_gap, actor_confidence, actor_gate,
                structured_terrain_latent, depth_terrain_residual,
                synthetic_height_measurements, analytic_terrain_latent,
                visual_height_measurements[step], visual_height_residual[step],
                visual_height_depth[step],
                visual_height_confidence_logits[step],
                visual_height_confidence[step],
                memory_height_residual, fused_height_residual,
                fused_height_memory_valid,
                latent_change.amax(dim=-1, keepdim=True),
                observed_new_frame.to(depth_seq.dtype),
                gap_course_index, retired_gap_count,
                translation_dynamics_safe.unsqueeze(-1).to(depth_seq.dtype),
                retirement_event_valid.unsqueeze(-1).to(depth_seq.dtype),
                gap_track_state,
                matched_translation_applied.to(depth_seq.dtype),
            )
            for key, value in zip(outputs, values):
                outputs[key].append(value)
            memory_gap = fused_gap
            memory_confidence = fused_confidence
            previous_depth_latent = depth_seq[step]
            memory_height_residual = fused_height_residual
            height_memory_valid = fused_height_memory_valid

        outputs = {key: torch.stack(value) for key, value in outputs.items()}
        terrain_latent = torch.stack(terrain_latents)
        outputs["terrain_latent"] = terrain_latent
        if squeezed:
            outputs = {key: value.squeeze(0) for key, value in outputs.items()}
            terrain_latent = terrain_latent.squeeze(0)
            self._gap_geometry_state = memory_gap.detach().flatten(-2).unsqueeze(0)
            self._gap_confidence_state = memory_confidence.detach().unsqueeze(0)
            self._previous_depth_latent_state = (
                previous_depth_latent.detach().unsqueeze(0)
            )
            self._height_residual_state = (
                memory_height_residual.detach().unsqueeze(0)
            )
            self._height_memory_valid_state = (
                height_memory_valid.detach().unsqueeze(0)
            )
        self._auxiliary_predictions = outputs
        return terrain_latent

    def embed_encoders_latent(self, observations, obs_slices, encoders, latents_order):
        """重写父类方法：用增强地形 latent 替换原 depth_latent

        关键设计：actor 观测维度不变
          - 原输入：[proprioception, depth_latent]
          - 新输入：[proprioception, terrain_latent]
          - 两者维度相同（depth_latent_size），actor 权重完全兼容

        增强模块输出路径（按配置启用）：
          - 空间高度桥：visual_height_spatial_raster_head / row_head / profile_head
          - 区间 Gap 桥：visual_gap_interval_head / multi_interval_head
          - 空间 Gap 头：visual_gap_spatial_head
          - 解析地形桥：reconstruct_height_measurements → analytic_height_encoder

        最终 terrain_latent 由 _fuse_temporal_gaps 生成，包含：
          - 结构化地形 latent（Gap 几何融合）
          - 深度地形残差（局部细节）
          - 解析地形 latent（Gap 几何重建）
        """
        if not self._multi_gap_actor_embedding:
            return EncoderActorCriticMixin.embed_encoders_latent(
                self, observations, obs_slices, encoders, latents_order
            )

        leading_dims = observations.shape[:-1]
        depth_slice, depth_shape = obs_slices[0]
        depth_input = observations[..., depth_slice].reshape(-1, *depth_shape)
        spatial_height_prediction = None
        spatial_gap_prediction = None
        interval_gap_prediction = None
        temporal_gap_prediction = None
        dedicated_depth_features = None
        if (
            self.use_spatial_visual_height_bridge
            or self.use_spatial_visual_height_row_bridge
            or self.use_spatial_visual_gap_interval_bridge
            or self.use_spatial_visual_gap_multi_interval_bridge
            or self.use_spatial_visual_height_profile_bridge
            or self.use_spatial_visual_gap_head
            or self.use_dedicated_visual_gap_observer
        ):
            spatial_features = encoders[0].conv(depth_input)
            depth_latent = encoders[0].head(
                spatial_features.flatten(start_dim=1)
            ).reshape(*leading_dims, -1)
            if self.use_spatial_visual_height_bridge:
                # Decode to the teacher grid while retaining spatial locality.
                # Confidence and depth have independent final filters instead
                # of sharing one vertical Linear projection.
                spatial_raw = self.visual_height_spatial_raster_head(
                    spatial_features
                )
                spatial_height_prediction = spatial_raw.flatten(start_dim=-2)
            if self.use_spatial_visual_height_row_bridge:
                row_features = spatial_features.mean(dim=-1).flatten(start_dim=1)
                row_raw = self.visual_height_spatial_row_head(
                    row_features
                ).reshape(*leading_dims, 2, 21)
                spatial_height_prediction = (
                    row_raw.unsqueeze(-1).expand(*leading_dims, 2, 21, 11)
                    .flatten(start_dim=-2)
                )
                spatial_height_prediction = spatial_height_prediction.reshape(
                    *leading_dims, 2, -1
                )
            if (
                self.use_spatial_visual_gap_interval_bridge
                or self.use_spatial_visual_gap_multi_interval_bridge
            ):
                interval_head = (
                    self.visual_gap_multi_interval_head
                    if self.use_spatial_visual_gap_multi_interval_bridge
                    else self.visual_gap_interval_head
                )
                interval_raw = interval_head(
                    spatial_features.mean(dim=-1).flatten(start_dim=1)
                ).reshape(
                    *leading_dims,
                    self.max_gap_slots
                    if self.use_spatial_visual_gap_multi_interval_bridge else 1,
                    4,
                )
                if not self.use_spatial_visual_gap_multi_interval_bridge:
                    interval_raw = interval_raw.squeeze(-2)
                self._latest_interval_raw = interval_raw
                interval_gap_prediction = interval_raw
                raster_raw = (
                    interval_raw[..., 0, :] if interval_raw.ndim > len(leading_dims) + 1
                    else interval_raw
                )
                presence_logit = raster_raw[..., 0:1]
                # The teacher scan spans [-0.5, 1.5] m. Width is constrained
                # to the task's physical range with a small safety margin.
                near_x = -0.5 + 3.0 * torch.sigmoid(
                    raster_raw[..., 1:2]
                )
                width = 0.2 + 0.7 * torch.sigmoid(
                    raster_raw[..., 2:3]
                )
                far_x = near_x + width
                interval_depth = F.softplus(raster_raw[..., 3:4])
                grid_x = self.height_measurement_grid.reshape(
                    21, 11, 2
                )[:, 0, 0].to(device=interval_raw.device)
                inside = (
                    (grid_x >= near_x)
                    & (grid_x <= far_x)
                )
                row_logits = torch.where(
                    inside,
                    presence_logit.expand_as(inside),
                    torch.full_like(
                        presence_logit.expand_as(inside), -20.0
                    ),
                )
                target_row_depth = (
                    interval_depth * self.height_measurements_scale
                ).expand_as(row_logits)
                # _fuse_temporal_gaps applies softplus to channel 1. Supply
                # its inverse so metric depth is not transformed twice.
                row_depth_raw = torch.log(
                    torch.expm1(target_row_depth).clamp_min(1.0e-8)
                )
                # Assign the two channels explicitly. The previous compact
                # stack/negative-dimension expansion silently interleaved the
                # interval depth into the confidence channel in closed-loop
                # inference, making every row exceed the write threshold.
                spatial_height_prediction = interval_raw.new_empty(
                    *leading_dims, 2, 21 * 11
                )
                spatial_height_prediction[..., 0, :] = (
                    row_logits.unsqueeze(-1).expand(*leading_dims, 21, 11)
                    .reshape(*leading_dims, 21 * 11)
                )
                spatial_height_prediction[..., 1, :] = (
                    row_depth_raw.unsqueeze(-1).expand(*leading_dims, 21, 11)
                    .reshape(*leading_dims, 21 * 11)
                )
            if self.use_dedicated_visual_gap_observer:
                dedicated_depth_features = (
                    self.dedicated_visual_gap_observer[:-1](depth_input)
                )
                spatial_gap_prediction = self.dedicated_visual_gap_observer[-1](
                    dedicated_depth_features
                ).reshape(*leading_dims, -1)
            elif self.use_spatial_visual_gap_head:
                spatial_gap_prediction = self.visual_gap_spatial_head(
                    spatial_features.flatten(start_dim=1)
                ).reshape(*leading_dims, -1)
            if self.use_spatial_visual_height_profile_bridge:
                spatial_height_prediction = (
                    self.visual_height_spatial_profile_head(
                        spatial_features.flatten(start_dim=1)
                    ).reshape(*leading_dims, 2, 21)
                    .unsqueeze(-1).expand(*leading_dims, 2, 21, 11)
                    .flatten(start_dim=-2)
                )
        else:
            depth_latent = encoders[0](depth_input).reshape(*leading_dims, -1)
        if self.use_visual_height_profile_bridge:
            profile_raw = self.visual_height_profile_head(depth_latent).reshape(
                *leading_dims, 2, 21
            )
            spatial_height_prediction = profile_raw.unsqueeze(-1).expand(
                *leading_dims, 2, 21, 11
            ).flatten(start_dim=-2)
        terrain_detail_latent = None
        if not self.use_analytic_height_bridge:
            terrain_detail_latent = self.terrain_detail_encoder(
                depth_input
            ).reshape(*leading_dims, -1)
        if self.use_temporal_gap_geometry_observer:
            depth_feature = dedicated_depth_features.reshape(
                *leading_dims, -1
            )
            proprio = self.get_estimator_latent().reshape(*leading_dims, -1)
            histories = self._append_temporal_observer_history(
                depth_feature, proprio
            )
            if len(leading_dims) == 1:
                temporal_geometry, temporal_confidence, temporal_raw = (
                    self.temporal_gap_geometry_observer(*histories)
                )
                temporal_gap_prediction = (
                    temporal_geometry.unsqueeze(0),
                    temporal_confidence.unsqueeze(0),
                )
            elif len(leading_dims) == 2:
                time_steps, batch_size = leading_dims
                flat_histories = tuple(
                    history.flatten(0, 1) for history in histories
                )
                temporal_geometry, temporal_confidence, temporal_raw = (
                    self.temporal_gap_geometry_observer(*flat_histories)
                )
                if self.temporal_gap_course_slots == 1:
                    temporal_geometry = temporal_geometry.reshape(
                        time_steps, batch_size, self.gap_feature_dim
                    )
                    temporal_confidence = temporal_confidence.reshape(
                        time_steps, batch_size
                    )
                    temporal_raw = temporal_raw.reshape(
                        time_steps, batch_size, 6
                    )
                else:
                    temporal_geometry = temporal_geometry.reshape(
                        time_steps,
                        batch_size,
                        self.temporal_gap_course_slots,
                        self.gap_feature_dim,
                    )
                    temporal_confidence = temporal_confidence.reshape(
                        time_steps,
                        batch_size,
                        self.temporal_gap_course_slots,
                    )
                    temporal_raw = temporal_raw.reshape(
                        time_steps,
                        batch_size,
                        self.temporal_gap_course_slots,
                        6,
                    )
                temporal_gap_prediction = (
                    temporal_geometry, temporal_confidence,
                )
            else:
                raise RuntimeError(
                    "temporal Gap observer supports [B,D] or [T,B,D] policy input"
                )
        terrain_latent = self._fuse_temporal_gaps(
            depth_latent,
            self.get_estimator_latent(),
            terrain_detail_latent=terrain_detail_latent,
            spatial_height_prediction=spatial_height_prediction,
            spatial_gap_prediction=spatial_gap_prediction,
            interval_gap_prediction=interval_gap_prediction,
            temporal_gap_prediction=temporal_gap_prediction,
        )
        if self.use_temporal_gap_geometry_observer:
            self._auxiliary_predictions["temporal_gap_raw"] = temporal_raw
        actor_latent = terrain_latent
        if self.use_belief_residual_adapter:
            actor_confidence = self._auxiliary_predictions[
                "actor_confidence"
            ]
            course_index = self._auxiliary_predictions[
                "gap_course_index"
            ]
            if self.belief_target_course_index is None:
                belief_reliability = actor_confidence.amax(
                    dim=-1, keepdim=True
                ).clamp(0.0, 1.0)
                belief_phase_gate = torch.ones_like(belief_reliability)
            else:
                target_mask = (
                    course_index == self.belief_target_course_index
                )
                target_confidence = torch.where(
                    target_mask, actor_confidence,
                    torch.zeros_like(actor_confidence),
                ).amax(dim=-1, keepdim=True).clamp(0.0, 1.0)
                belief_phase_gate = torch.ones_like(target_confidence)
                if self.belief_residual_near_x_cutoff is not None:
                    target_near_x = torch.where(
                        target_mask,
                        self._auxiliary_predictions["actor_gap"][..., 0],
                        torch.full_like(actor_confidence, -torch.inf),
                    ).amax(dim=-1, keepdim=True)
                    belief_phase_gate = torch.sigmoid(
                        (
                            target_near_x
                            - self.belief_residual_near_x_cutoff
                        ) / self.belief_residual_near_x_temperature
                    )
                belief_reliability = (
                    target_confidence * belief_phase_gate
                ).clamp(0.0, 1.0)

            # Independent Gap1 window.  It is driven by the immutable
            # course-0 identity and the retained belief interval, never by
            # simulator position or contact labels.  Once Gap1 retires its
            # confidence becomes zero and this path closes monotonically.
            gap1_mask = course_index == 0
            gap1_confidence = torch.where(
                gap1_mask,
                actor_confidence,
                torch.zeros_like(actor_confidence),
            ).amax(dim=-1, keepdim=True).clamp(0.0, 1.0)
            gap1_near_x = torch.where(
                gap1_mask,
                self._auxiliary_predictions["actor_gap"][..., 0],
                torch.full_like(actor_confidence, -torch.inf),
            ).amax(dim=-1, keepdim=True)
            gap1_far_x = torch.where(
                gap1_mask,
                self._auxiliary_predictions["actor_gap"][..., 2],
                torch.full_like(actor_confidence, -torch.inf),
            ).amax(dim=-1, keepdim=True)
            gap1_phase_gate = self.gap1_phase_window_gate(
                gap1_near_x,
                gap1_far_x,
                self.gap1_phase_near_x_start,
                self.gap1_phase_far_x_end,
                self.gap1_phase_gate_temperature,
            )
            gap1_reliability = (
                gap1_confidence * gap1_phase_gate
            ).clamp(0.0, 1.0)
            belief_adapter_input = terrain_latent
            proprio_adapter_input = self.get_estimator_latent()
            if self._module_audit_options["belief_shuffle"]:
                # Single-step input is [B,D], recurrent PPO/evaluation input
                # is [T,B,D].  Roll only the environment axis, never time.
                batch_dim = 1 if terrain_latent.ndim >= 3 else 0
                if terrain_latent.shape[batch_dim] > 1:
                    belief_adapter_input = torch.roll(
                        terrain_latent, shifts=1, dims=batch_dim,
                    )
                    belief_reliability = torch.roll(
                        belief_reliability, shifts=1, dims=batch_dim,
                    )
                    belief_phase_gate = torch.roll(
                        belief_phase_gate, shifts=1, dims=batch_dim,
                    )
                    gap1_reliability = torch.roll(
                        gap1_reliability, shifts=1, dims=batch_dim,
                    )
                    gap1_phase_gate = torch.roll(
                        gap1_phase_gate, shifts=1, dims=batch_dim,
                    )
            belief_residual = self.belief_adapter(belief_adapter_input)
            # Do not even add a numerical zero in the lossless mode.  This
            # keeps the base action path bitwise identical to the original
            # EncoderStateAcRecurrent policy.
            if self.belief_fusion_alpha.item() == 0.0:
                actor_latent = depth_latent
            else:
                actor_latent = depth_latent + (
                    self.belief_fusion_alpha.to(
                        device=depth_latent.device,
                        dtype=depth_latent.dtype,
                    )
                    * belief_reliability
                    * belief_residual
                )
                if self.gap1_phase_adapter_alpha.item() != 0.0:
                    gap1_phase_residual = self.gap1_phase_adapter(
                        torch.cat((
                            belief_adapter_input,
                            proprio_adapter_input,
                        ), dim=-1)
                    )
                    actor_latent = actor_latent + (
                        self.gap1_phase_residual_scale.to(
                            device=depth_latent.device,
                            dtype=depth_latent.dtype,
                        )
                        * self.gap1_phase_adapter_alpha.to(
                            device=depth_latent.device,
                            dtype=depth_latent.dtype,
                        )
                        * gap1_reliability
                        * gap1_phase_residual
                    )
                else:
                    gap1_phase_residual = torch.zeros_like(
                        belief_residual
                    )
            if self.belief_fusion_alpha.item() == 0.0:
                gap1_phase_residual = torch.zeros_like(belief_residual)
            self._auxiliary_predictions["belief_residual"] = belief_residual
            self._auxiliary_predictions[
                "belief_reliability"
            ] = belief_reliability
            self._auxiliary_predictions[
                "belief_phase_gate"
            ] = belief_phase_gate
            self._auxiliary_predictions[
                "belief_fusion_alpha"
            ] = torch.full_like(
                belief_reliability,
                self.belief_fusion_alpha.item(),
            )
            self._auxiliary_predictions[
                "gap1_phase_residual"
            ] = gap1_phase_residual
            self._auxiliary_predictions[
                "gap1_phase_reliability"
            ] = gap1_reliability
            self._auxiliary_predictions[
                "gap1_phase_gate"
            ] = gap1_phase_gate
            self._auxiliary_predictions[
                "gap1_phase_adapter_alpha"
            ] = torch.full_like(
                gap1_reliability,
                self.gap1_phase_adapter_alpha.item(),
            )
            self._auxiliary_predictions[
                "gap1_phase_residual_scale"
            ] = torch.full_like(
                gap1_reliability,
                self.gap1_phase_residual_scale.item(),
            )
        if self.use_dynamics_belief_adapter:
            # The target used to train this head is simulator-only, but the
            # forward input is exactly the estimator GRU feature available on
            # the deployed robot.  Tanh matches the normalized [-1, 1] label
            # contract and keeps causal ablations bounded.
            dynamics_observations = get_subobs_by_components(
                observations,
                component_names=self.estimator_obs_components,
                obs_segments=self.obs_segments,
            )
            dynamics_hidden = (
                self._active_gap_hidden.dynamics_history
                if self._active_gap_hidden is not None else None
            )
            dynamics_latent = self.dynamics_memory(
                dynamics_observations,
                None,
                dynamics_hidden,
            )
            dynamics_belief = torch.tanh(
                self.dynamics_belief_head(dynamics_latent)
            )
            actor_dynamics_belief = dynamics_belief
            if self._module_audit_options["dynamics_shuffle"]:
                batch_dim = 1 if dynamics_belief.ndim >= 3 else 0
                if dynamics_belief.shape[batch_dim] > 1:
                    actor_dynamics_belief = torch.roll(
                        dynamics_belief, shifts=1, dims=batch_dim,
                    )
            dynamics_residual = self.dynamics_belief_adapter(
                actor_dynamics_belief
            )
            # Preserve exact legacy actions: alpha zero skips the addition,
            # rather than adding a floating-point numerical zero.
            if self.dynamics_fusion_alpha.item() != 0.0:
                actor_latent = actor_latent + (
                    self.dynamics_residual_scale.to(
                        device=depth_latent.device,
                        dtype=depth_latent.dtype,
                    )
                    * self.dynamics_fusion_alpha.to(
                        device=depth_latent.device,
                        dtype=depth_latent.dtype,
                    )
                    * dynamics_residual
                )
            self._auxiliary_predictions[
                "dynamics_belief"
            ] = dynamics_belief
            self._auxiliary_predictions[
                "dynamics_latent"
            ] = dynamics_latent
            self._auxiliary_predictions[
                "actor_dynamics_belief"
            ] = actor_dynamics_belief
            self._auxiliary_predictions[
                "dynamics_residual"
            ] = dynamics_residual
            self._auxiliary_predictions[
                "dynamics_fusion_alpha"
            ] = torch.full_like(
                dynamics_belief[..., :1],
                self.dynamics_fusion_alpha.item(),
            )
            self._auxiliary_predictions[
                "dynamics_residual_scale"
            ] = torch.full_like(
                dynamics_belief[..., :1],
                self.dynamics_residual_scale.item(),
            )
        self._auxiliary_predictions["depth_input_min"] = depth_input.amin(
            dim=(-3, -2, -1)
        ).reshape(*leading_dims, 1)
        self._auxiliary_predictions["depth_input_max"] = depth_input.amax(
            dim=(-3, -2, -1)
        ).reshape(*leading_dims, 1)
        self._auxiliary_predictions["depth_input_mean"] = depth_input.mean(
            dim=(-3, -2, -1)
        ).reshape(*leading_dims, 1)
        if self._latest_interval_raw is not None:
            self._auxiliary_predictions["gap_interval_raw"] = (
                self._latest_interval_raw
            )
        return torch.cat((
            observations[..., :depth_slice.start],
            actor_latent,
            observations[..., depth_slice.stop:],
        ), dim=-1)

    def act(self, observations, masks=None, hidden_states=None, inference=False):
        """执行前向动作决策

        流程：
          1. 解包 MultiGapActorHiddenState（包含 base 循环状态 + Gap 记忆）
          2. 标记 _multi_gap_actor_embedding=True，使 embed_encoders_latent
             进入增强路径（否则走父类标准路径）
          3. 调用父类 act() 执行标准循环前向
          4. finally 块清理临时状态

        注意：
          - hidden_states 必须为 MultiGapActorHiddenState 类型
          - _active_masks 和 _active_observations 用于审计模式下的有效步过滤
        """
        if hidden_states is not None:
            if not isinstance(hidden_states, MultiGapActorHiddenState):
                raise TypeError(
                    "MultiGapStudentPolicy expects MultiGapActorHiddenState"
                )
            self._active_gap_hidden = hidden_states
            base_hidden = hidden_states.base
        else:
            self._active_gap_hidden = None
            base_hidden = None
        self._active_masks = masks
        self._active_observations = observations
        self._multi_gap_actor_embedding = True
        try:
            return super().act(
                observations,
                masks=masks,
                hidden_states=base_hidden,
                inference=inference,
            )
        finally:
            self._multi_gap_actor_embedding = False
            self._active_gap_hidden = None
            self._active_masks = None
            self._active_observations = None

    def reset(self, dones=None):
        """重置策略和时序记忆状态

        两种模式：
          1. dones=None：所有 episode 重置，清空所有记忆状态
          2. dones 为布尔张量：仅重置结束的 episode，保留继续的 episode 状态

        重置的变量：
          - gap_geometry: 清零（新 episode 从零开始检测 Gap）
          - gap_confidence: 清零
          - previous_depth_latent: 清零（防止沿用上一 episode 结束帧）
          - height_residual: 清零
          - height_memory_valid: 清零
        """
        super().reset(dones)
        self.dynamics_memory.reset(dones)
        if dones is None:
            self._gap_geometry_state = None
            self._gap_confidence_state = None
            self._previous_depth_latent_state = None
            self._height_residual_state = None
            self._height_memory_valid_state = None
            self._ego_motion_history_state = None
            self._temporal_depth_feature_state = None
            self._temporal_proprio_state = None
            self._temporal_history_valid_state = None
            return
        if self._gap_geometry_state is not None:
            self._gap_geometry_state[:, dones] = 0.0
            self._gap_confidence_state[:, dones] = 0.0
            self._previous_depth_latent_state[:, dones] = 0.0
            self._height_residual_state[:, dones] = 0.0
            self._height_memory_valid_state[:, dones] = 0.0
            if self._ego_motion_history_state is not None:
                self._ego_motion_history_state[:, dones] = 0.0
            if self._temporal_depth_feature_state is not None:
                self._temporal_depth_feature_state[dones] = 0.0
                self._temporal_proprio_state[dones] = 0.0
                self._temporal_history_valid_state[dones] = 0.0

    def get_hidden_states(self):
        """获取当前隐藏状态（用于 episode 内循环延续）

        返回 MultiGapActorHiddenState，包含：
          - base: 父类循环网络隐藏状态
          - gap_geometry: 当前 Gap 几何记忆
          - gap_confidence: 当前 Gap 置信度记忆
          - previous_depth_latent: 上一帧深度 latent（用于 stale-safe）
          - height_residual: 当前高度残差记忆
          - height_memory_valid: 高度记忆有效性标志

        这些状态在 episode 间不保留（reset 时清零），仅在 episode 内
        通过 hidden_states 参数传递给下一步 act()。
        """
        hidden = super().get_hidden_states()
        if self._gap_geometry_state is None:
            return hidden
        actor_hidden = MultiGapActorHiddenState(
            base=hidden.actor,
            gap_geometry=self._gap_geometry_state,
            gap_confidence=self._gap_confidence_state,
            previous_depth_latent=self._previous_depth_latent_state,
            height_residual=self._height_residual_state,
            height_memory_valid=self._height_memory_valid_state,
            temporal_depth_history=(
                self._temporal_depth_feature_state.flatten(1).unsqueeze(0)
                if self._temporal_depth_feature_state is not None else None
            ),
            temporal_proprio_history=(
                self._temporal_proprio_state.flatten(1).unsqueeze(0)
                if self._temporal_proprio_state is not None else None
            ),
            temporal_history_valid=(
                self._temporal_history_valid_state.flatten(1).unsqueeze(0)
                if self._temporal_history_valid_state is not None else None
            ),
            dynamics_history=self.dynamics_memory.hidden_states,
        )
        return hidden._replace(actor=actor_hidden)

    def get_auxiliary_predictions(self):
        """获取最近一次前向传播的所有辅助预测

        返回字典，包含用于审计和监督的中间变量：
          - 视觉检测：visual_gap, visual_confidence
          - 传播记忆：propagated_gap, propagated_confidence
          - 融合输出：fused_gap, fused_confidence
          - Actor 输入：actor_gap, actor_confidence, actor_gate
          - 深度质量：depth_quality, depth_is_new, depth_frame_age
          - Ego-motion：ego_motion, motion_uncertainty
          - 地形 latent：structured_terrain_latent, analytic_terrain_latent
          - 审计元数据：gap_course_index, retired_gap_count, gap_track_state

        这些预测不进入 actor 决策，仅用于：
          1. 训练时的监督损失计算
          2. 离线审计和诊断
          3. 模块消融实验
        """
        return self._auxiliary_predictions


class TemporalBeliefLeapPolicy(MultiGapStudentPolicy):
    """model_25000-compatible leap policy with a lossless TTBE residual.

    The class deliberately reuses the audited temporal Gap tracker while
    changing its actor interface: the original depth latent is preserved and
    belief enters only through ``belief_adapter``.  With alpha exactly zero,
    the actor input and base recurrent state evolution match the original
    ``EncoderStateAcRecurrent`` policy bit for bit.
    """

    def __init__(self, *args, **kwargs):
        kwargs["use_belief_residual_adapter"] = True
        # P3 admits only the downstream Gap2 belief.  Corrections are useful
        # while approaching it, but the compact-task privileged teacher is
        # not a valid second-takeoff controller; smoothly restore the frozen
        # model_25000 path inside the final approach zone.
        kwargs.setdefault("belief_target_course_index", 1)
        kwargs.setdefault("belief_residual_near_x_cutoff", 0.55)
        kwargs.setdefault("belief_residual_near_x_temperature", 0.10)
        super().__init__(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True):
        """Load pre-proprio-Gap1 checkpoints without weakening strictness.

        The new adapter is zero-initialized and disabled, so filling only its
        absent tensors preserves every legacy action exactly.  Any unrelated
        missing or unexpected key is still handled by PyTorch's strict load.
        The short-lived terrain-only experimental adapter is migrated by
        copying its belief columns and zero-padding the new proprio columns,
        which preserves that checkpoint's function exactly.
        """
        optional_keys = {
            "gap1_phase_adapter.model.0.weight",
            "gap1_phase_adapter.model.0.bias",
            "gap1_phase_adapter.model.2.weight",
            "gap1_phase_adapter.model.2.bias",
            "gap1_phase_adapter_alpha",
            "gap1_phase_residual_scale",
        }
        current = super().state_dict()
        missing_optional = optional_keys.difference(state_dict)
        first_weight = "gap1_phase_adapter.model.0.weight"
        incompatible_terrain_only = (
            first_weight in state_dict
            and state_dict[first_weight].shape != current[first_weight].shape
        )
        if missing_optional or incompatible_terrain_only:
            upgraded = state_dict.copy()
            if hasattr(state_dict, "_metadata"):
                upgraded._metadata = state_dict._metadata
            for name in missing_optional:
                upgraded[name] = current[name]
            if "gap1_phase_adapter_alpha" in missing_optional:
                upgraded["gap1_phase_adapter_alpha"] = torch.zeros_like(
                    current["gap1_phase_adapter_alpha"]
                )
            if incompatible_terrain_only:
                old_weight = state_dict[first_weight]
                new_weight = torch.zeros_like(current[first_weight])
                if (
                    old_weight.shape[0] != new_weight.shape[0]
                    or old_weight.shape[1] > new_weight.shape[1]
                ):
                    raise RuntimeError(
                        "Unsupported Gap1 adapter input migration: {} -> {}"
                        .format(tuple(old_weight.shape), tuple(new_weight.shape))
                    )
                new_weight[:, :old_weight.shape[1]].copy_(old_weight)
                upgraded[first_weight] = new_weight
            state_dict = upgraded
        return super().load_state_dict(state_dict, strict=strict)
