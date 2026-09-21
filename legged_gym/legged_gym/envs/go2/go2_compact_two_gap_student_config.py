"""Two-slot depth Student curriculum for consecutive compact Gaps.

The offline train/held-out data come from exact two-Gap rollouts labelled by
teacher23400. Actor observations remain deployable depth plus proprioception;
auxiliary geometry is loss-only.
"""

from os import path as osp

from legged_gym.envs.go2.go2_compact_multi_gap_teacher_config import (
    FINAL_SPACING_RANGE,
    compact_spawn_x,
    make_compact_teacher_track_kwargs,
)
from legged_gym.envs.go2.go2_compact_multi_gap_ttbe_config import (
    LOGS_ROOT,
    Go2CompactMultiGapTTBECfg,
    Go2CompactMultiGapTTBECfgPPO,
)


NUM_GAPS = 2
EXACT_TWO_GAP_TEACHER_CHECKPOINT = osp.join(
    LOGS_ROOT,
    "compact_two_gap_privileged_teacher_go2",
    "Sep08_11-03-32_exact_2g_fullrandom_safe_from23400_v2_env256",
    "model_24000.pt",
)
TWO_GAP_SPLIT_ROOT = osp.join(
    LOGS_ROOT,
    "go2_compact_two_gap_reactive_trajs",
    "teacher23400_2g_v2_geometry_split8006_g8",
)
TWO_GAP_TRAIN_DATASET_DIR = osp.join(TWO_GAP_SPLIT_ROOT, "train")
TWO_GAP_HELDOUT_DATASET_DIR = osp.join(TWO_GAP_SPLIT_ROOT, "heldout")


class Go2CompactTwoGapStudentCfg(Go2CompactMultiGapTTBECfg):
    """Exactly two physical Gaps with the validated compact distribution."""

    class asset(Go2CompactMultiGapTTBECfg.asset):
        # The generic Go2 config replaces every URDF velocity limit with
        # 35 rad/s, including the calf's physical 15.7 rad/s limit. T6 uses
        # the hardware limits with a 5% execution margin so PhysX and the
        # safety audit enforce the same joint-specific contract.
        dof_velocity_override = [
            28.595, 28.595, 14.915,
            28.595, 28.595, 14.915,
            28.595, 28.595, 14.915,
            28.595, 28.595, 14.915,
        ]

    class init_state(Go2CompactMultiGapTTBECfg.init_state):
        pos = [compact_spawn_x(NUM_GAPS, FINAL_SPACING_RANGE), 0.0, 0.4]

    class terrain(Go2CompactMultiGapTTBECfg.terrain):
        # The two-slot online residual stage uses at most 16 camera envs on
        # the available GPU.  Building the inherited 64-column heightfield
        # wastes memory even when --num_envs is smaller and can OOM PhysX.
        num_cols = 16
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(
            NUM_GAPS,
            FINAL_SPACING_RANGE,
            compact_spacing_probability=0.70,
        )

    class auxiliary_supervision(
        Go2CompactMultiGapTTBECfg.auxiliary_supervision
    ):
        max_gap_slots = NUM_GAPS
        # PPO-only privileged reward state.  None of these fields is exposed
        # to the Student actor; they make the training milestones match the
        # strict evaluation predicates instead of rewarding a one-frame foot
        # touch after Gap1 or a dynamically unstable final landing.
        enable_compact_phase_rewards = True
        phase_gap_clear_margin = 0.05
        phase_platform_edge_margin = 0.05
        phase_platform_stable_steps = 5
        landing_min_base_height = 0.15
        landing_max_base_height = 0.80
        landing_max_abs_roll = 0.60
        landing_max_abs_pitch = 0.70
        landing_min_contact_feet = 1
        final_contact_steps = 5
        # Terminate before a transient hard-stop contact becomes the formal
        # five-step sustained-limit event.  This is a low-level deployment
        # watchdog; its state is not part of the Student observation.
        dof_pos_hard_watchdog_steps = 4
        # Loss-only normalized dynamics labels.  They are read from the
        # randomized simulator properties but are never part of actor/critic
        # observations.  Ordering: friction, COM xyz, added mass, 12 motors.
        include_robot_config_supervision = True
        nominal_friction = 1.0
        friction_scale = 1.0
        nominal_base_com = [0.021112, 0.0, -0.005366]
        base_com_scale = [0.2, 0.1, 0.2]
        nominal_base_mass = 6.921
        added_mass_center = 2.0
        added_mass_scale = 1.0
        motor_strength_center = 1.0
        motor_strength_scale = 0.2

    class rewards(Go2CompactMultiGapTTBECfg.rewards):
        class scales(Go2CompactMultiGapTTBECfg.rewards.scales):
            # Sparse milestones supplement, rather than replace, the original
            # leap locomotion/safety reward.  In particular, platform_stable
            # requires five consecutive physically stable control steps.
            compact_gap_clear = 1.5
            compact_platform_stable = 2.5
            compact_course_success = 6.0
            # Training counterpart of 1_play.py's formal position-limit audit.
            # This uses simulator state only for reward calculation; it is
            # never appended to the deployed actor observation.
            dof_pos_safety_margin = -5.0

    class control(Go2CompactMultiGapTTBECfg.control):
        # T6 deployable low-level safety projection. It is applied after
        # action delay and motor-strength randomization using current motor
        # state, with margin below the hardware torque saturation threshold.
        computer_clip_torque = True
        computer_clip_torque_use_actual_state = True
        computer_clip_torque_limit_scale = 0.90


class Go2CompactTwoGapStudentCfgPPO(Go2CompactMultiGapTTBECfgPPO):
    """Two-slot Student with an alpha-zero, rollback-safe TTBE branch."""

    class policy(Go2CompactMultiGapTTBECfgPPO.policy):
        max_gap_slots = NUM_GAPS
        max_course_gaps = NUM_GAPS
        temporal_gap_course_slots = NUM_GAPS
        # Keep the TTBE wiring local and explicit.  The recurrent observer
        # tracks the two physical Gap identities from deployable depth; the
        # residual adapter is a hard bypass while belief_fusion_alpha == 0.
        use_dedicated_visual_gap_observer = True
        bounded_spatial_gap_head = True
        use_temporal_gap_geometry_observer = True
        use_belief_residual_adapter = True
        # Training-split takeoff calibration: common translation only. This
        # does not encode Gap width/spacing and cannot create a missing slot.
        temporal_gap_longitudinal_offset = -0.022
        use_regular_gap_prior = False
        # T5 residual control is gated by the immutable Gap2 course identity.
        # This prevents the small adapter from learning a belief-independent
        # global action bias during Gap1 and directly tests whether retained
        # Gap2 belief improves the second crossing. Alpha=0 remains bitwise
        # lossless regardless of this gate.
        belief_target_course_index = 1
        belief_fusion_alpha = 0.0
        # Disabled for all legacy checkpoints.  T6 Gap1-local adaptation
        # enables this zero-initialized path explicitly after checkpoint
        # loading while retaining the admitted Gap2 adapter unchanged.
        gap1_phase_adapter_alpha = 0.0
        gap1_phase_residual_scale = 0.05
        gap1_phase_near_x_start = 1.10
        gap1_phase_far_x_end = -0.15
        gap1_phase_gate_temperature = 0.10
        # Checkpoint-compatible proprioceptive dynamics belief.  Alpha zero
        # is an exact hard bypass for every legacy model; selective training
        # enables it only after loading the starting checkpoint.
        use_dynamics_belief_adapter = True
        dynamics_belief_dim = 17
        dynamics_belief_hidden_size = 64
        dynamics_fusion_alpha = 0.0
        dynamics_residual_scale = 0.05

    class algorithm(Go2CompactMultiGapTTBECfgPPO.algorithm):
        # Online relabelling uses the exact-domain teacher that passed the
        # three-seed, 300-episode full-randomization audit.
        teacher_ac_path = EXACT_TWO_GAP_TEACHER_CHECKPOINT
        # Disabled by default. DAgger continuation can explicitly freeze the
        # starting student as a deployable action-space trust-region target.
        action_anchor_loss_coef = 0.0
        action_anchor_beta = 0.02
        # Disabled unless the selective Gap1 PPO stage requests it.
        gap1_action_delta_loss_coef = 0.0
        gap1_action_delta_beta = 0.02
        gap1_action_delta_offphase_only = False
        gap1_teacher_action_loss_coef = 0.0
        dynamics_belief_loss_coef = 0.0
        dynamics_belief_loss_beta = 0.05
        dynamics_belief_warmup_steps = 10

    class runner(Go2CompactMultiGapTTBECfgPPO.runner):
        experiment_name = "distill_compact_two_gap_student_go2"
        run_name = "teacher23400_2slot_depth_student_v2"
        policy_class_name = "TemporalBeliefLeapPolicy"
        max_iterations = 76
        save_interval = 25
        log_interval = 25

        class pretrain_dataset(
            Go2CompactMultiGapTTBECfgPPO.runner.pretrain_dataset
        ):
            data_dir = TWO_GAP_TRAIN_DATASET_DIR
            keep_latest_n_trajs = 0
