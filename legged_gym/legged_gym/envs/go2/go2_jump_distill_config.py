"""Distill the single-skill Go2 jump teacher into a depth-based student.

Teacher observation:
    proprioception + privileged height measurements
Student observation:
    proprioception + forward depth image
"""

from collections import OrderedDict
from os import path as osp

from legged_gym.envs.go2.go2_config import Go2RoughCfgPPO
from legged_gym.envs.go2.go2_jump_config import Go2JumpCfg, Go2JumpCfgPPO


# TwoStageRunner continuously trains from the collected rollout dataset.
multi_process_ = True

logs_root = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)

JUMP_TEACHER_RUN = osp.join(
    logs_root,
    "jump_go2",
    (
        "Jul09_11-35-21_Skills_jump_pEnergySubsteps7.e-6_rTrackVel5.e+0_"
        "pTorqueExceed1.e+0_pPosY8.e-1_pTorques4.e-5_pHipPos5.e+0_"
        "pDorErr1.5e-1_noPenCurriculum_noCurriculum_noPush_"
        "allowNegativeReward_fromJun04_14-19-57"
    ),
)

# The existing checkpoint filename contains a literal space before ".pt".
JUMP_TEACHER_CHECKPOINT = osp.join(JUMP_TEACHER_RUN, "model_22000.pt")


class Go2JumpDistillCfg(Go2JumpCfg):
    """Jump environment with deployable student observations."""

    class env(Go2JumpCfg.env):
        num_envs = 256

        # lin_vel is present as a supervised target, then replaced by the
        # student's estimator output before the actor sees it.
        obs_components = [
            "lin_vel",
            "ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos",
            "dof_vel",
            "last_actions",
            "forward_depth",
        ]

        privileged_obs_components = [
            "lin_vel",
            "ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos",
            "dof_vel",
            "last_actions",
            "height_measurements",
        ]

        # Match the successful Leap DAgger setup: the teacher consumes the
        # current privileged state and height scan, while the deployable
        # student still consumes delayed proprioception and forward depth.
        # Weakening the teacher with the student's latency reduced online
        # Jump collection success from about 96% to about 50%, so it produced
        # poor corrective labels precisely near the obstacle.
        privileged_obs_gets_privilege = True

    class terrain(Go2JumpCfg.terrain):
        if multi_process_:
            num_rows = 4
            num_cols = 1
        else:
            num_rows = 10
            num_cols = 20

        curriculum = False

    class sensor(Go2JumpCfg.sensor):
        class forward_camera:
            obs_components = ["forward_depth"]
            resolution = [120, 160]
            resized_resolution = [48, 64]
            output_resolution = [48, 64]

            position = dict(
                mean=[0.24, -0.0175, 0.12],
                std=[0.01, 0.0025, 0.03],
            )
            rotation = dict(
                lower=[-0.1, 0.37, -0.1],
                upper=[0.1, 0.43, 0.1],
            )

            horizontal_fov = [86, 90]
            crop_top_bottom = [12, 0]
            crop_left_right = [7, 9]
            near_plane = 0.05
            depth_range = [0.0, 3.0]

            latency_range = [0.08, 0.142]
            latency_resampling_time = 5.0
            refresh_duration = 1 / 10

    class commands(Go2JumpCfg.commands):
        is_goal_based = False

        class ranges(Go2JumpCfg.commands.ranges):
            lin_vel_x = [1.5, 1.8]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class control(Go2JumpCfg.control):
        # Go2Jump's teacher was trained in LeggedRobotField, where the
        # computer-side target-position pre-clipping path is not applied.
        # RobotFieldNoisy does implement that path, so explicitly disable it
        # to keep student rollout/evaluation dynamics aligned with the teacher
        # and the clean BC dataset. Final motor torque saturation remains on.
        computer_clip_torque = False

    class termination(Go2JumpCfg.termination):
        timeout_at_finished = True
        success_pos_x = 3.4

    class normalization(Go2JumpCfg.normalization):
        class obs_scales(Go2JumpCfg.normalization.obs_scales):
            forward_depth = 1.0

    class noise(Go2JumpCfg.noise):
        # First learn the visual trigger without sensor corruption. Noise can
        # be enabled later for deployment-oriented fine-tuning.
        add_noise = False

        class noise_scales(Go2JumpCfg.noise.noise_scales):
            forward_depth = 0.0
            commands = 0.1
            lin_vel = 0.1
            ang_vel = 0.1
            projected_gravity = 0.02
            dof_pos = 0.02
            dof_vel = 0.2
            last_actions = 0.0

        class forward_depth:
            stereo_min_distance = 0.175
            stereo_far_distance = 1.2
            stereo_far_noise_std = 0.08
            stereo_near_noise_std = 0.02
            stereo_full_block_artifacts_prob = 0.008
            stereo_full_block_values = [0.0, 0.25, 0.5, 1.0, 3.0]
            stereo_full_block_height_mean_std = [62, 1.5]
            stereo_full_block_width_mean_std = [3, 0.01]
            stereo_half_block_spark_prob = 0.02
            stereo_half_block_value = 3000
            sky_artifacts_prob = 0.0001
            sky_artifacts_far_distance = 2.0
            sky_artifacts_values = [0.6, 1.0, 1.2, 1.5, 1.8]
            sky_artifacts_height_mean_std = [2, 3.2]
            sky_artifacts_width_mean_std = [2, 3.2]

    class sim(Go2JumpCfg.sim):
        no_camera = False


class Go2JumpDistillCfgPPO(Go2JumpCfgPPO):
    """Pure supervised jump distillation from the rollout dataset."""

    class algorithm(Go2JumpCfgPPO.algorithm):
        entropy_coef = 0.0
        using_ppo = False
        num_learning_epochs = 8
        num_mini_batches = 2
        learning_rate = 3e-4
        optimizer_class_name = "AdamW"

        distill_target = "l1"
        distillation_loss_coef = 1.0
        action_labels_from_sample = False

        # Keep the same action-only objective as the successful Leap recipe.
        # The delayed 10 Hz camera frame and the teacher's current height scan
        # do not share a timestamp, so direct latent matching gives the visual
        # encoder a contradictory target near the jump trigger.
        distill_latent_obs_component_mapping = None
        distill_latent_coef = 0.0

        teacher_act_prob = 0.0
        teacher_policy_class_name = "EncoderStateAcRecurrent"
        teacher_ac_path = JUMP_TEACHER_CHECKPOINT

        class teacher_policy(Go2JumpCfgPPO.policy):
            num_actor_obs = 48 + 21 * 11
            num_critic_obs = 48 + 21 * 11
            num_actions = 12

            obs_segments = OrderedDict([
                ("lin_vel", (3,)),
                ("ang_vel", (3,)),
                ("projected_gravity", (3,)),
                ("commands", (3,)),
                ("dof_pos", (12,)),
                ("dof_vel", (12,)),
                ("last_actions", (12,)),
                ("height_measurements", (1, 21, 11)),
            ])

    class policy(Go2RoughCfgPPO.policy):
        estimator_obs_components = [
            "ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos",
            "dof_vel",
            "last_actions",
        ]
        estimator_target_components = ["lin_vel"]
        replace_state_prob = 1.0

        class estimator_kwargs:
            hidden_sizes = [128, 64]
            nonlinearity = "CELU"

        encoder_component_names = ["forward_depth"]
        encoder_class_name = "Conv2dHeadModel"

        class encoder_kwargs:
            channels = [16, 32, 32]
            kernel_sizes = [5, 4, 3]
            strides = [2, 2, 1]
            hidden_sizes = [128]
            use_maxpool = True
            nonlinearity = "LeakyReLU"

        critic_encoder_component_names = ["height_measurements"]
        critic_encoder_class_name = "MlpModel"

        class critic_encoder_kwargs:
            hidden_sizes = [128, 64]
            nonlinearity = "CELU"

        encoder_output_size = 32
        init_noise_std = 0.1

    if multi_process_:
        runner_class_name = "TwoStageRunner"

    class runner(Go2JumpCfgPPO.runner):
        policy_class_name = "EncoderStateAcRecurrent"
        algorithm_class_name = "EstimatorTPPO"
        experiment_name = "distill_jump_go2"
        num_steps_per_env = 32

        if multi_process_:
            pretrain_iterations = -1

            class pretrain_dataset:
                data_dir = osp.join(logs_root, "go2_jump_distill_trajs")
                dataset_loops = -1
                random_shuffle_traj_order = True
                keep_latest_n_trajs = 1500
                starting_frame_range = [0, 50]

        # Reuse the teacher's recurrent policy, action head, critic and velocity
        # estimator; replace only its height-map encoder with the depth encoder.
        resume = True
        load_run = JUMP_TEACHER_RUN
        checkpoint = -1
        ckpt_manipulator = "replace_encoder0"

        run_name = "Jump_1skill_fromJul09_11-35-21"
        max_iterations = 60000
        save_interval = 200
        log_interval = 100
