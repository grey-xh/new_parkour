"""Depth-student collection/training config for the admitted compact teacher."""

from os import path as osp

from legged_gym.envs.go2.go2_compact_multi_gap_teacher_config import (
    FINAL_SPACING_RANGE,
    Go2CompactTeacher3GVariableSpacingRandCfg,
    compact_spawn_x,
    make_compact_teacher_track_kwargs,
)
from legged_gym.envs.go2.go2_multi_gap_leap_config import (
    Go2MultiGapLeapCfg,
    Go2MultiGapLeapCfgPPO,
)


NUM_GAPS = 3
FINAL_LANDING_MARGIN = 0.20
LOGS_ROOT = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)
TEACHER_CHECKPOINT = osp.join(
    LOGS_ROOT,
    "compact_multi_gap_teacher_go2",
    "Aug24_14-20-39_S5_FINAL_3G_width0.30-0.50_"
    "spacing0.30-1.00_fullRand",
    "model_23400.pt",
)
DATASET_DIR = osp.join(
    LOGS_ROOT,
    "go2_compact_multi_gap_ttbe_trajs",
    "teacher23400_3g_v2_geometry_split8240",
    "train",
)
HELDOUT_DATASET_DIR = osp.join(
    LOGS_ROOT,
    "go2_compact_multi_gap_ttbe_trajs",
    "teacher23400_3g_v2_geometry_split8240",
    "heldout",
)


class Go2CompactMultiGapTTBECfg(Go2MultiGapLeapCfg):
    """Same compact physics as the teacher, with deployable depth observations."""

    class env(Go2MultiGapLeapCfg.env):
        num_envs = 64
        episode_length_s = 10.0

    class init_state(Go2MultiGapLeapCfg.init_state):
        pos = [compact_spawn_x(NUM_GAPS, FINAL_SPACING_RANGE), 0.0, 0.4]

    class terrain(Go2MultiGapLeapCfg.terrain):
        selected = "CompactMultiGapTrack"
        num_rows = 1
        num_cols = 64
        max_init_terrain_level = 0
        curriculum = False
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(
            NUM_GAPS,
            FINAL_SPACING_RANGE,
            compact_spacing_probability=0.70,
        )

    class commands(Go2MultiGapLeapCfg.commands):
        resampling_time = 1.0e9

        class ranges(Go2MultiGapLeapCfg.commands.ranges):
            lin_vel_x = [1.50, 1.80]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class domain_rand(Go2CompactTeacher3GVariableSpacingRandCfg.domain_rand):
        # Collection does not add pushes; every other dynamics range is copied
        # from the final privileged-teacher task.
        push_robots = False

    class control(Go2MultiGapLeapCfg.control):
        # Match LeggedRobotField, which trained the privileged teacher without
        # RobotFieldNoisy's additional target-position pre-clipping.
        computer_clip_torque = False

    class termination(Go2MultiGapLeapCfg.termination):
        # Go2MultiGapLeap uses each sampled course's real final edge and stable
        # contact rather than a conservative fixed-x finish threshold.
        timeout_at_finished = False
        timeout_at_border = True

    class auxiliary_supervision:
        enabled = True
        max_gap_slots = NUM_GAPS
        passed_margin = 0.10
        gap_spacing = FINAL_SPACING_RANGE
        contact_force_threshold = 1.0
        dynamic_compact_success = True
        final_landing_margin = FINAL_LANDING_MARGIN
        final_contact_steps = 3


class Go2CompactMultiGapTTBECfgPPO(Go2MultiGapLeapCfgPPO):
    """Teacher labels plus deployable observations for compact Student v1."""

    class algorithm(Go2MultiGapLeapCfgPPO.algorithm):
        teacher_ac_path = TEACHER_CHECKPOINT
        teacher_act_prob = 0.0
        action_labels_from_sample = False
        temporal_gap_loss_coef = 2.0

    class policy(Go2MultiGapLeapCfgPPO.policy):
        max_gap_slots = NUM_GAPS
        max_course_gaps = NUM_GAPS
        use_regular_gap_prior = False
        gap_association_skip_min_platform = 0.25
        gap_new_object_min_platform = 0.25
        # T4 is an alpha-zero, control-independent terrain observer.  The
        # dedicated branch preserves image-space geometry while the temporal
        # head consumes its feature history plus the frozen estimator GRU.
        use_dedicated_visual_gap_observer = True
        bounded_spatial_gap_head = True
        use_temporal_gap_geometry_observer = True
        use_spatial_visual_gap_interval_bridge = False
        use_spatial_visual_gap_multi_interval_bridge = False
        use_belief_residual_adapter = True
        belief_target_course_index = None
        belief_fusion_alpha = 0.0

    class runner(Go2MultiGapLeapCfgPPO.runner):
        experiment_name = "distill_compact_multi_gap_ttbe_go2"
        run_name = "teacher23400_3g_depth_student_v1"
        policy_class_name = "TemporalBeliefLeapPolicy"
        max_iterations = 60000
        save_interval = 100
        log_interval = 25

        class pretrain_dataset(
            Go2MultiGapLeapCfgPPO.runner.pretrain_dataset
        ):
            data_dir = DATASET_DIR
            dataset_loops = -1
            random_shuffle_traj_order = True
            # The v2 train split contains 1,805 complete trajectories.  Zero
            # means "use every available trajectory"; a value larger than the
            # split size makes RolloutDataset wait forever for online data.
            keep_latest_n_trajs = 0
            starting_frame_range = [0, 1]

        resume = False
        load_run = None
        checkpoint = -1
        load_optimizer = False
