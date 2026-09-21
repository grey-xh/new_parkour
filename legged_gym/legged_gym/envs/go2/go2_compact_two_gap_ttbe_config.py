"""Compact two-Gap data/training task for the model_25000 TTBE stage.

The first Gap stays at the same course coordinate as the validated single-Gap
student.  Only the far-edge-to-near-edge platform before Gap2 is shortened.
Ground truth is exported solely as auxiliary training/audit supervision and is
never appended to the deployed actor observation.
"""

from os import path as osp

from legged_gym.envs.go2.go2_leap_distill_ttbe_config import (
    Go2LeapDistillTTBECfg,
    Go2LeapDistillTTBECfgPPO,
)
from legged_gym.envs.go2.go2_multi_gap_leap_config import (
    Go2MultiGapLeapCfgPPO,
)
from legged_gym.envs.go2.go2_multi_gap_leap_terrain_config import (
    FIRST_GAP_OFFSET,
    MAX_GAP_WIDTH,
    MIN_GAP_WIDTH,
    TRACK_BLOCK_LENGTH,
    conservative_success_pos_x,
    make_multi_gap_barrier_kwargs,
)


NUM_GAPS = 2
COMPACT_GAP_SPACING = 0.40
LOGS_ROOT = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)
COMPACT_DATASET_DIR = osp.join(
    LOGS_ROOT,
    "go2_compact_two_gap_ttbe_trajs",
    "spacing040_width03_05_camera10hz_latency_v1_split",
    "train",
)


class Go2CompactTwoGapTTBECfg(Go2LeapDistillTTBECfg):
    """Two compact physical Gaps with real 10 Hz delayed depth."""

    class env(Go2LeapDistillTTBECfg.env):
        num_envs = 64
        episode_length_s = 10.0

    class terrain(Go2LeapDistillTTBECfg.terrain):
        num_rows = 1
        num_cols = 40
        max_init_terrain_level = 0
        curriculum = False
        BarrierTrack_kwargs = make_multi_gap_barrier_kwargs(
            Go2LeapDistillTTBECfg.terrain.BarrierTrack_kwargs,
            num_gaps=NUM_GAPS,
            min_gap_width=MIN_GAP_WIDTH,
            max_gap_width=MAX_GAP_WIDTH,
            gap_spacing=COMPACT_GAP_SPACING,
            # Do not couple these to compact spacing: Gap1 must not move.
            track_block_length=TRACK_BLOCK_LENGTH,
            first_gap_offset=FIRST_GAP_OFFSET,
        )

    class domain_rand(Go2LeapDistillTTBECfg.domain_rand):
        randomize_friction = False
        randomize_base_mass = False
        randomize_com = False
        randomize_motor = False
        init_base_pos_range = {"x": [0.4, 0.4], "y": [0.0, 0.0]}
        init_base_rot_range = {
            "roll": [0.0, 0.0],
            "pitch": [0.0, 0.0],
            "yaw": [0.0, 0.0],
        }
        init_base_vel_range = {
            key: [0.0, 0.0]
            for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        init_dof_pos_ratio_range = [1.0, 1.0]
        init_dof_vel_range = [0.0, 0.0]
        push_robots = False

    class commands(Go2LeapDistillTTBECfg.commands):
        resampling_time = 1.0e9

        class ranges(Go2LeapDistillTTBECfg.commands.ranges):
            lin_vel_x = [1.65, 1.65]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class termination(Go2LeapDistillTTBECfg.termination):
        timeout_at_finished = True
        timeout_at_border = True
        success_pos_x = conservative_success_pos_x(
            num_gaps=NUM_GAPS,
            max_gap_width=MAX_GAP_WIDTH,
            gap_spacing=COMPACT_GAP_SPACING,
            track_block_length=TRACK_BLOCK_LENGTH,
            first_gap_offset=FIRST_GAP_OFFSET,
        )

    class auxiliary_supervision:
        enabled = True
        max_gap_slots = NUM_GAPS
        passed_margin = 0.10
        gap_spacing = COMPACT_GAP_SPACING
        contact_force_threshold = 1.0


class Go2CompactTwoGapTTBECfgPPO(Go2LeapDistillTTBECfgPPO):
    """Offline TTBE-only optimization while model_25000 stays frozen."""

    class algorithm(Go2MultiGapLeapCfgPPO.algorithm):
        # The frozen actor makes behavior-cloning gradients irrelevant in P2;
        # all optimized modules are driven by the auxiliary belief losses.
        using_ppo = False
        teacher_act_prob = 0.0
        terrain_teacher_forcing_prob = 0.0
        terrain_latent_loss_coef = 0.0
        visual_height_loss_coef = 0.0
        num_learning_epochs = 1
        num_mini_batches = 8

    class policy(Go2LeapDistillTTBECfgPPO.policy):
        max_gap_slots = NUM_GAPS
        max_course_gaps = NUM_GAPS
        use_regular_gap_prior = False
        regular_gap_spacing = COMPACT_GAP_SPACING
        gap_association_skip_min_platform = 0.25
        gap_new_object_min_platform = 0.25
        # Correct an early tentative track with later stable observations, but
        # freeze geometry as soon as takeoff dynamics make depth unreliable.
        update_matched_gap_memory = True
        update_matched_gap_memory_when_dynamics_safe = True
        matched_gap_geometry_update_gain = 0.50
        # Kept disabled until the write-quality gate passes independent replay.
        # It never affects new identity creation.
        use_reliability_write_gate = False
        reliability_write_gate_threshold = 0.50
        # Every new physical identity requires two independent 10 Hz frames.
        # A single high-confidence hallucination otherwise shifts Gap1 into
        # course slot 1 and permanently corrupts Gap2 identity.
        single_frame_confirm_confidence = None
        # Two-frame identity confirmation suppresses single-frame outliers;
        # 0.90 preserves more Gap2 observations while the event-window edge
        # P95 remains below 0.20 m.
        analytic_gap_confidence_threshold = 0.90
        # P2.1 uses the full frozen 2-D depth feature map. The former compact
        # interval head averaged away the lateral feature dimension and had
        # roughly 0.6 m single-frame Gap2 P95 edge error.
        use_spatial_visual_gap_head = True
        bounded_spatial_gap_head = True
        use_dedicated_visual_gap_observer = True
        use_spatial_visual_gap_multi_interval_bridge = False
        use_spatial_visual_gap_interval_bridge = False
        # model_25000's frozen deployable velocity estimator is more stable on
        # this new compact distribution than the freshly supervised motion
        # head; use it for inter-frame geometry propagation.
        use_kinematic_ego_motion = True
        kinematic_ego_motion_forward_scale = 1.072
        use_command_ego_motion = False
        use_temporal_camera_motion_compensation = False
        use_temporal_gap_reprojection = False
        # Geometry-stage only. Enable after separately training and auditing
        # the depth/proprio history observer; this remains false by default.
        use_temporal_gap_geometry_observer = False
        temporal_gap_history_steps = 64
        temporal_gap_confidence_threshold = 0.80
        hold_final_gap_until_reset = True
        belief_fusion_alpha = 0.0

    class runner(Go2LeapDistillTTBECfgPPO.runner):
        experiment_name = "distill_compact_two_gap_ttbe_go2"
        run_name = "model25000_alpha0_ttbe_only_spacing040"
        runner_class_name = "TwoStageRunner"
        policy_class_name = "TemporalBeliefLeapPolicy"
        algorithm_class_name = "MultiGapDistillationTPPO"
        pretrain_iterations = -1
        num_steps_per_env = 32
        max_iterations = 2000
        save_interval = 100
        log_interval = 20

        class pretrain_dataset:
            data_dir = COMPACT_DATASET_DIR
            dataset_loops = -1
            random_shuffle_traj_order = True
            keep_latest_n_trajs = 0
            starting_frame_range = [0, 1]

        resume = False
        load_run = None
        ckpt_manipulator = None
        load_optimizer = False
