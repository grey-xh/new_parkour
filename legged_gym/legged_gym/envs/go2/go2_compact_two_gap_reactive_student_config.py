"""Reactive depth Student for the exact compact two-Gap course.

This is the Stage-3 baseline from 907guide.md.  It deliberately keeps the
plain current-frame depth policy: no TTBE slots, temporal terrain belief, or
privileged geometry is available to the deployed actor.
"""

from legged_gym.envs.go2.go2_compact_reactive_student_config import (
    Go2CompactReactiveStudentCfgPPO,
)
from legged_gym.envs.go2.go2_compact_two_gap_student_config import (
    EXACT_TWO_GAP_TEACHER_CHECKPOINT,
    Go2CompactTwoGapStudentCfg,
    TWO_GAP_TRAIN_DATASET_DIR,
)


class Go2CompactTwoGapReactiveStudentCfg(Go2CompactTwoGapStudentCfg):
    """Exact two-Gap randomized environment with deployable observations."""

    pass


class Go2CompactTwoGapReactiveStudentCfgPPO(
    Go2CompactReactiveStudentCfgPPO
):
    """Offline teacher23400 action distillation into current-frame depth."""

    class algorithm(Go2CompactReactiveStudentCfgPPO.algorithm):
        teacher_ac_path = EXACT_TWO_GAP_TEACHER_CHECKPOINT
        critical_action_loss_weight = 1.0
        critical_gap_near_min = -0.5
        critical_gap_near_max = 1.5
        action_anchor_loss_coef = 0.0
        action_anchor_beta = 0.02
        action_anchor_critical_scale = 1.0

    class runner(Go2CompactReactiveStudentCfgPPO.runner):
        experiment_name = "distill_compact_two_gap_reactive_student_go2"
        run_name = "teacher23400_2g_reactive_depth_split8006_g8_v1"
        # 190500 / (64*32) = 93.02 iterations per complete data pass.
        # Two hundred iterations provide about 2.15 passes while retaining
        # checkpoints for held-out and closed-loop selection.
        max_iterations = 200
        save_interval = 25
        log_interval = 10
        algorithm_class_name = "CriticalEstimatorTPPO"

        class pretrain_dataset(
            Go2CompactReactiveStudentCfgPPO.runner.pretrain_dataset
        ):
            data_dir = TWO_GAP_TRAIN_DATASET_DIR
            dataset_loops = -1
            random_shuffle_traj_order = True
            keep_latest_n_trajs = 0
            starting_frame_range = [0, 1]
