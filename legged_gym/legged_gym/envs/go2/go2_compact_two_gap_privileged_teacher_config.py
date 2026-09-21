"""Exact-domain privileged teacher for the compact two-Gap Student task.

This task intentionally uses :class:`Go2MultiGapLeap`, just like the deployed
Student.  The only actor-side privilege is the 21x11 height scan in place of
the depth camera.  Terrain geometry, reset randomization, actuator dynamics,
safety projection, rewards and the stable final-landing predicate are inherited
unchanged from the Student environment.
"""

from legged_gym.envs.go2.go2_compact_two_gap_student_config import (
    Go2CompactTwoGapStudentCfg,
)
from legged_gym.envs.go2.go2_leap_config import Go2LeapCfgPPO


PRIVILEGED_TERRAIN_OBSERVATIONS = [
    "lin_vel",
    "ang_vel",
    "projected_gravity",
    "commands",
    "dof_pos",
    "dof_vel",
    "last_actions",
    "height_measurements",
]


class Go2CompactTwoGapPrivilegedTeacherCfg(Go2CompactTwoGapStudentCfg):
    """Two-Gap full-random task with height-scan actor observations."""

    class env(Go2CompactTwoGapStudentCfg.env):
        # Keep actor and critic layouts identical to the admitted privileged
        # model_23400 architecture (48 proprio + 21*11 terrain samples).
        obs_components = list(PRIVILEGED_TERRAIN_OBSERVATIONS)
        privileged_obs_components = list(PRIVILEGED_TERRAIN_OBSERVATIONS)
        num_envs = 512

    class sensor(Go2CompactTwoGapStudentCfg.sensor):
        class proprioception(
            Go2CompactTwoGapStudentCfg.sensor.proprioception
        ):
            # A privileged teacher is allowed the current simulator state.  The
            # Student retains its configured latency, and distillation already
            # invokes teacher policies on this same current privileged buffer.
            latency_range = [0.0, 0.0]

    class terrain(Go2CompactTwoGapStudentCfg.terrain):
        # Cameras, rather than physics, forced the Student task to 16 columns.
        # Give the privileged PPO population 128 independently sampled courses;
        # each course still comes from the identical width/spacing distribution.
        num_cols = 128

    class sim(Go2CompactTwoGapStudentCfg.sim):
        # The actor has no depth component, so the exact-domain teacher does not
        # create or render cameras.  This changes neither physics nor control.
        no_camera = True

    class rewards(Go2CompactTwoGapStudentCfg.rewards):
        class scales(Go2CompactTwoGapStudentCfg.rewards.scales):
            # The low-level projection enforces torque limits.  Penalizing the
            # remaining joint-speed excursions teaches a demonstrator suitable
            # for the Student's sustained-limit safety gate.
            dof_vel_limits = -5.0
            # Match the formal evaluator's recovered URDF hard-limit range.
            # The inherited soft-limit term still supplies an earlier margin.
            dof_pos_safety_margin = -5.0


class Go2CompactTwoGapPrivilegedTeacherCfgPPO(Go2LeapCfgPPO):
    """Fresh-optimizer PPO fine-tuning from the shape-compatible model_23400."""

    class algorithm(Go2LeapCfgPPO.algorithm):
        learning_rate = 2.0e-5
        entropy_coef = 1.0e-3
        schedule = "fixed"

    class policy(Go2LeapCfgPPO.policy):
        pass

    class runner(Go2LeapCfgPPO.runner):
        experiment_name = "compact_two_gap_privileged_teacher_go2"
        run_name = "exact_student_domain_fullrandom_safe_from_teacher23400"
        resume = False
        load_run = None
        checkpoint = -1
        load_optimizer = False
        max_iterations = 1200
        save_interval = 25
        log_interval = 10
        # A compact course always begins at a physical reset.  Randomizing only
        # the episode counter produces artificial immediate timeouts and invalid
        # recurrent history without changing the robot's physical state.
        start_at_episode_reset = True
