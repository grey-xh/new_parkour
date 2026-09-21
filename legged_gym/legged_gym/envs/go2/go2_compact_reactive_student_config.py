"""Reactive depth-student baseline for the compact three-Gap course."""

from os import path as osp

from legged_gym.envs.go2.go2_compact_multi_gap_ttbe_config import (
    Go2CompactMultiGapTTBECfg,
    LOGS_ROOT,
    TEACHER_CHECKPOINT,
)
from legged_gym.envs.go2.go2_leap_distill_config import Go2LeapDistillCfgPPO


SPLIT_ROOT = osp.join(
    LOGS_ROOT,
    "go2_compact_multi_gap_ttbe_trajs",
    "teacher23400_3g_v2_geometry_split8240",
)
TRAIN_DATASET_DIR = osp.join(SPLIT_ROOT, "train")
HELDOUT_DATASET_DIR = osp.join(SPLIT_ROOT, "heldout")


class Go2CompactReactiveStudentCfg(Go2CompactMultiGapTTBECfg):
    """Same compact environment, with no oracle fields in actor observations."""

    pass


class Go2CompactReactiveStudentCfgPPO(Go2LeapDistillCfgPPO):
    """Current-frame depth baseline before any explicit terrain-belief memory."""

    # Pure offline imitation uses the two-stage dataset runner and never creates
    # Isaac Gym or cameras when train.py receives --offline_dataset_only.
    runner_class_name = "TwoStageRunner"

    class algorithm(Go2LeapDistillCfgPPO.algorithm):
        teacher_ac_path = TEACHER_CHECKPOINT
        teacher_act_prob = 0.0
        action_labels_from_sample = False
        using_ppo = False
        distillation_loss_coef = 1.0
        distill_target = "l1"

    class policy(Go2LeapDistillCfgPPO.policy):
        # EncoderStateAcRecurrent consumes the 48x64 depth frame directly.
        # It has no Gap slots, geometry tracker, temporal observer, TTBE fusion,
        # belief adapter, fixed-spacing prior, or auxiliary-GT actor input.
        pass

    class runner(Go2LeapDistillCfgPPO.runner):
        experiment_name = "distill_compact_reactive_student_go2"
        run_name = "teacher23400_3g_reactive_depth_split8240_v1"
        policy_class_name = "EncoderStateAcRecurrent"
        algorithm_class_name = "EstimatorTPPO"
        pretrain_iterations = -1
        num_steps_per_env = 32
        save_interval = 100
        log_interval = 25
        # 155355 / (64*32) = 75.86 iterations per raw dataset pass.  Stop at
        # 200 (~2.64 passes) for held-out and closed-loop selection instead of
        # inheriting the generic 60000-iteration ceiling.
        max_iterations = 200

        class pretrain_dataset:
            data_dir = TRAIN_DATASET_DIR
            dataset_loops = -1
            random_shuffle_traj_order = True
            keep_latest_n_trajs = 0
            # Recurrent sequences always begin at the recorded episode start;
            # a random mid-episode zero hidden state is not a valid baseline.
            starting_frame_range = [0, 1]

        resume = False
        load_run = None
        checkpoint = -1
        ckpt_manipulator = None
        load_optimizer = False
