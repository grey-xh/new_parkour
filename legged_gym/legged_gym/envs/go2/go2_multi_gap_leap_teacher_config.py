"""Privileged multi-gap leap teacher initialized from the single-gap expert."""

from os import path as osp

from legged_gym.envs.go2.go2_leap_config import Go2LeapCfg, Go2LeapCfgPPO
from legged_gym.envs.go2.go2_multi_gap_leap_terrain_config import (
    conservative_success_pos_x,
    make_multi_gap_barrier_kwargs,
)


LOGS_ROOT = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)
SOURCE_TEACHER_RUN = osp.join(
    LOGS_ROOT,
    "leap_go2",
    "Jul03_17-07-06_Go2Leap",
)


class Go2MultiGapLeapTeacherCfg(Go2LeapCfg):
    """Three randomized gaps with privileged height-map actor observations."""

    class env(Go2LeapCfg.env):
        # A conservative default for the larger five-block terrain. Override
        # with --num_envs after checking available GPU memory.
        num_envs = 512
        episode_length_s = 12.0

    class terrain(Go2LeapCfg.terrain):
        num_rows = 1
        num_cols = 40
        max_init_terrain_level = 0
        curriculum = False
        BarrierTrack_kwargs = make_multi_gap_barrier_kwargs(
            Go2LeapCfg.terrain.BarrierTrack_kwargs
        )

    class termination(Go2LeapCfg.termination):
        timeout_at_finished = True
        timeout_at_border = True
        success_pos_x = conservative_success_pos_x()

    class domain_rand(Go2LeapCfg.domain_rand):
        push_robots = False


class Go2MultiGapLeapTeacherCfgPPO(Go2LeapCfgPPO):
    """PPO fine-tuning configuration strictly compatible with model_22000."""

    class algorithm(Go2LeapCfgPPO.algorithm):
        # Use a smaller fresh-optimizer learning rate for distribution shift
        # from one gap / long platforms to consecutive one-metre platforms.
        learning_rate = 5.0e-5
        entropy_coef = 2.0e-3

    class runner(Go2LeapCfgPPO.runner):
        experiment_name = "multi_gap_leap_teacher_go2"
        run_name = "Gap3_width0.3-0.8_spacing1.0_from_teacher22000"
        resume = True
        load_run = SOURCE_TEACHER_RUN
        checkpoint = 22000
        load_optimizer = False
        max_iterations = 10000
        save_interval = 200
        log_interval = 50
