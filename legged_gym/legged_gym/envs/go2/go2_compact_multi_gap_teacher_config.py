"""Staged PPO configs for a privileged compact multi-gap Go2 teacher."""

from copy import deepcopy

from legged_gym.envs.go2.go2_leap_config import Go2LeapCfg, Go2LeapCfgPPO
from legged_gym.utils.terrain.compact_multi_gap_track import (
    required_sequence_block_length,
)


GAP_WIDTH_RANGE = (0.30, 0.50)
FINAL_SPACING_RANGE = (0.30, 1.00)
COMPACT_SPACING_RANGE = (0.30, 0.50)
SEQUENCE_INITIAL_OFFSET = 0.40
SEQUENCE_LANDING_LENGTH = 0.80
APPROACH_DISTANCE = 2.40


def make_compact_teacher_track_kwargs(
    num_gaps,
    spacing,
    compact_spacing_probability=0.0,
):
    """Build a self-contained BarrierTrack config for one N-gap sequence."""
    kwargs = deepcopy(Go2LeapCfg.terrain.BarrierTrack_kwargs)
    block_length = required_sequence_block_length(
        num_gaps=num_gaps,
        max_gap_width=GAP_WIDTH_RANGE[1],
        gap_spacing=spacing,
        initial_offset=SEQUENCE_INITIAL_OFFSET,
        landing_length=SEQUENCE_LANDING_LENGTH,
    )
    kwargs.update(
        options=["leap"],
        randomize_obstacle_order=False,
        n_obstacles_per_track=1,
        track_block_length=block_length,
        terminal_flat_block=True,
        virtual_terrain=False,
        # Compact platforms are deliberately flat.  Robustness is introduced
        # by explicit physics randomization in the final stage, not by changing
        # the 0.40 m platform geometry with Perlin noise.
        add_perlin_noise=False,
    )
    kwargs["leap"] = deepcopy(kwargs["leap"])
    kwargs["leap"].update(
        length=GAP_WIDTH_RANGE,
        gap_spacing=None,
        sequence_count=int(num_gaps),
        sequence_spacing=(
            list(map(float, spacing))
            if isinstance(spacing, (tuple, list))
            else float(spacing)
        ),
        sequence_spacing_compact_probability=float(compact_spacing_probability),
        sequence_spacing_compact_range=(
            list(COMPACT_SPACING_RANGE)
            if compact_spacing_probability > 0.0
            else None
        ),
        sequence_initial_offset=SEQUENCE_INITIAL_OFFSET,
        sequence_landing_length=SEQUENCE_LANDING_LENGTH,
    )
    return kwargs


def compact_spawn_x(num_gaps, spacing):
    """Place Gap1 at the same 2.4 m approach distance in every stage."""
    block_length = required_sequence_block_length(
        num_gaps,
        GAP_WIDTH_RANGE[1],
        spacing,
        SEQUENCE_INITIAL_OFFSET,
        SEQUENCE_LANDING_LENGTH,
    )
    return block_length + SEQUENCE_INITIAL_OFFSET - APPROACH_DISTANCE


class Go2CompactTeacherBaseCfg(Go2LeapCfg):
    """Shared task definition; subclasses only change N and spacing."""

    class env(Go2LeapCfg.env):
        num_envs = 512
        episode_length_s = 10.0

    class terrain(Go2LeapCfg.terrain):
        selected = "CompactMultiGapTrack"
        num_rows = 1
        num_cols = 40
        max_init_terrain_level = 0
        curriculum = False

    class commands(Go2LeapCfg.commands):
        class ranges(Go2LeapCfg.commands.ranges):
            lin_vel_x = [1.50, 1.80]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class compact_teacher:
        contact_force_threshold = 1.0
        clear_margin = 0.05
        platform_edge_margin = 0.03
        takeoff_edge_tolerance = 0.08
        takeoff_delay_grace_s = 0.08
        final_landing_margin = 0.20
        final_contact_steps = 3

    class termination(Go2LeapCfg.termination):
        # Completion is decided from the true final-gap geometry by the task.
        timeout_at_finished = False
        timeout_at_border = True

    class domain_rand(Go2LeapCfg.domain_rand):
        # Stages 1-6 isolate the task curriculum. Stage 7 restores the full
        # model_22000 physics ranges while retaining identical control timing.
        randomize_friction = True
        friction_range = [0.8, 1.2]
        randomize_base_mass = False
        randomize_com = False
        randomize_motor = False
        push_robots = False
        init_base_pos_range = dict(x=[-0.10, 0.10], y=[-0.10, 0.10])
        init_base_rot_range = dict(
            roll=[-0.05, 0.05],
            pitch=[-0.05, 0.05],
            yaw=[-0.05, 0.05],
        )
        init_base_vel_range = dict(
            x=[0.0, 0.8],
            y=[-0.1, 0.1],
            z=[-0.1, 0.1],
            roll=[-0.2, 0.2],
            pitch=[-0.2, 0.2],
            yaw=[-0.2, 0.2],
        )
        init_dof_vel_range = [-2.0, 2.0]

    class rewards(Go2LeapCfg.rewards):
        class scales(Go2LeapCfg.rewards.scales):
            termination = -2.0
            compact_gap_clear = 1.5
            compact_platform_touchdown = 1.0
            compact_next_takeoff = 1.5
            compact_course_success = 6.0
            compact_platform_delay = -0.25


class Go2CompactTeacher2G100Cfg(Go2CompactTeacherBaseCfg):
    """Stage 1: ordinary two-gap PPO with a one-metre platform."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(2, 1.00), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(2, 1.00)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 8.0


class Go2CompactTeacher2G080Cfg(Go2CompactTeacherBaseCfg):
    """Stage 2a: shorten the two-gap platform to 0.80 m."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(2, 0.80), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(2, 0.80)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 8.0


class Go2CompactTeacher2G060Cfg(Go2CompactTeacherBaseCfg):
    """Stage 2b: shorten the two-gap platform to 0.60 m."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(2, 0.60), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(2, 0.60)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 8.0


class Go2CompactTeacher2G040Cfg(Go2CompactTeacherBaseCfg):
    """Stage 2c: target 0.40 m platform with two gaps."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(2, 0.40), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(2, 0.40)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 8.0


class Go2CompactTeacher3G040Cfg(Go2CompactTeacherBaseCfg):
    """Stage 3a: add Gap3 while retaining the target spacing."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(3, 0.40), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(3, 0.40)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 10.0


class Go2CompactTeacher4G040Cfg(Go2CompactTeacherBaseCfg):
    """Stage 3b: add Gap4 while retaining the target spacing."""

    class init_state(Go2CompactTeacherBaseCfg.init_state):
        pos = [compact_spawn_x(4, 0.40), 0.0, 0.4]

    class terrain(Go2CompactTeacherBaseCfg.terrain):
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(4, 0.40)

    class env(Go2CompactTeacherBaseCfg.env):
        episode_length_s = 12.0


class Go2CompactTeacher4G040RandCfg(Go2CompactTeacher4G040Cfg):
    """Stage 4/final: full model_22000 dynamics and friction randomization."""

    class domain_rand(Go2LeapCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.0, 2.0]
        randomize_base_mass = True
        added_mass_range = [1.0, 3.0]
        randomize_com = True

        class com_range:
            x = [-0.2, 0.2]
            y = [-0.1, 0.1]
            z = [-0.2, 0.2]

        randomize_motor = True
        leg_motor_strength_range = [0.8, 1.2]
        push_robots = False
        init_base_pos_range = dict(x=[-0.20, 0.20], y=[-0.25, 0.25])
        init_base_rot_range = dict(
            roll=[-0.10, 0.10],
            pitch=[-0.10, 0.10],
            yaw=[-0.10, 0.10],
        )
        init_base_vel_range = dict(
            x=[-0.2, 1.5],
            y=[-0.2, 0.2],
            z=[-0.2, 0.2],
            roll=[-1.0, 1.0],
            pitch=[-1.0, 1.0],
            yaw=[-1.0, 1.0],
        )
        init_dof_vel_range = [-5.0, 5.0]


class Go2CompactTeacher3G040RandCfg(Go2CompactTeacher3G040Cfg):
    """Final three-gap teacher with the complete physics randomization."""

    class domain_rand(Go2CompactTeacher4G040RandCfg.domain_rand):
        pass


class Go2CompactTeacher3GVariableSpacingRandCfg(Go2CompactTeacher3G040RandCfg):
    """Final teacher: independent widths and independently sampled platforms.

    Seventy percent of platforms are sampled from the difficult 0.30--0.50 m
    compact interval.  The remainder cover 0.30--1.00 m so the same policy
    also learns to resume normal locomotion before the next leap.
    """

    class init_state(Go2CompactTeacher3G040RandCfg.init_state):
        pos = [compact_spawn_x(3, FINAL_SPACING_RANGE), 0.0, 0.4]

    class terrain(Go2CompactTeacher3G040RandCfg.terrain):
        # Terrain geometry is static after simulator construction.  Using 128
        # columns gives the 512 training robots 128 independently sampled
        # courses instead of repeatedly sharing only 40 sequences.
        num_cols = 128
        BarrierTrack_kwargs = make_compact_teacher_track_kwargs(
            3,
            FINAL_SPACING_RANGE,
            compact_spacing_probability=0.70,
        )


class Go2CompactTeacherBaseCfgPPO(Go2LeapCfgPPO):
    """Fresh-optimizer fine-tuning compatible with model_22000."""

    class algorithm(Go2LeapCfgPPO.algorithm):
        learning_rate = 5.0e-5
        entropy_coef = 2.0e-3

    class runner(Go2LeapCfgPPO.runner):
        experiment_name = "compact_multi_gap_teacher_go2"
        resume = False
        load_run = None
        checkpoint = -1
        load_optimizer = False
        max_iterations = 2000
        save_interval = 200
        log_interval = 50


class Go2CompactTeacher2G100CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S1_2G_spacing1.00_from_model22000"
        max_iterations = 3000


class Go2CompactTeacher2G080CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S2a_2G_spacing0.80"
        max_iterations = 2000


class Go2CompactTeacher2G060CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S2b_2G_spacing0.60"
        max_iterations = 2000


class Go2CompactTeacher2G040CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S2c_2G_spacing0.40"
        max_iterations = 3000


class Go2CompactTeacher3G040CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S3a_3G_spacing0.40"
        max_iterations = 3000


class Go2CompactTeacher4G040CfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S3b_4G_spacing0.40"
        max_iterations = 4000


class Go2CompactTeacher4G040RandCfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S4_FINAL_4G_spacing0.40_fullRand"
        max_iterations = 5000


class Go2CompactTeacher3G040RandCfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S4_FINAL_3G_spacing0.40_fullRand"
        max_iterations = 400


class Go2CompactTeacher3GVariableSpacingRandCfgPPO(Go2CompactTeacherBaseCfgPPO):
    class runner(Go2CompactTeacherBaseCfgPPO.runner):
        run_name = "S5_FINAL_3G_width0.30-0.50_spacing0.30-1.00_fullRand"
        max_iterations = 1000
