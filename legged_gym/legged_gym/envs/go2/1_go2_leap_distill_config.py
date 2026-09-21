"""Go2 首版跨沟蒸馏数据集的正式训练配置。

学生策略从已验收的教师策略权重开始训练。加载检查点时只把教师的高度图
编码器替换为学生的深度图编码器；状态估计器、循环记忆模块、Actor 和动作
输出头继续沿用教师权重。
"""

from os import path as osp

from legged_gym.envs.go2.go2_leap_distill_config import (
    Go2LeapDistillCfg,
    Go2LeapDistillCfgPPO,
)
from legged_gym.utils.helpers import merge_dict

# 日志根目录：<项目根目录>/logs。
LOGS_ROOT = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)
# 已验收的跨沟教师策略所在训练目录。
TEACHER_RUN = osp.join(
    LOGS_ROOT,
    "leap_go2",
    "Jul03_17-07-06_Go2Leap",
)
# 使用第 22000 次迭代保存的教师模型生成动作标签并初始化学生策略。
TEACHER_CHECKPOINT = osp.join(TEACHER_RUN, "model_22000.pt")
# 只包含教师成功跨沟轨迹的离线蒸馏数据集目录。
DATASET_DIR = osp.join(
    LOGS_ROOT,
    "go2_leap_distill_trajs_v1",
    "teacher_model_22000_success",
)


class Go2LeapDistillV1Cfg(Go2LeapDistillCfg):
    """轨迹采集与离线蒸馏所使用的环境配置。"""

    class env(Go2LeapDistillCfg.env):
        # 即使处于离线蒸馏阶段，每个环境仍会创建一套带噪声的深度相机仿真。
        # 因此该参数会同时影响 Isaac Gym 相机显存占用，以及每轮从
        # RolloutDataset 加载的循环网络序列数量。
        #
        # 参考配置：
        #   8 GB GPU：32 个环境，已验证可以训练
        #   24 GB RTX 4090：建议从 128 个环境开始
        #   24 GB RTX 4090：只有单轮冒烟测试的峰值显存低于约 21-22 GB 时，
        #                   才建议继续尝试 256 个环境
        #
        # num_envs 不需要等于数据集中的轨迹数量。例如设置为 1024 时，
        # 会创建 1024 套仿真相机，并生成 1024 x num_steps_per_env 的训练
        # rollout，足以耗尽 24 GB 显存。
        # 命令行参数 --num_envs 会覆盖这里的默认值。
        num_envs = 128
        episode_length_s = 8.0  # 单回合最长仿真时间，单位为秒。

    class terrain(Go2LeapDistillCfg.terrain):
        # 当前学生目标是平整跑道上的单沟跨越。明确关闭赛道内部和边界的
        # Perlin 起伏；沟槽本身仍由 ``options=["leap"]`` 生成，沟宽与沟深
        # 保持原有随机范围。显式写在正式 v1 任务中，避免父配置将来变更后
        # 意外重新开启粗糙地形。
        BarrierTrack_kwargs = merge_dict(
            Go2LeapDistillCfg.terrain.BarrierTrack_kwargs,
            dict(
                add_perlin_noise=False,
                border_perlin_noise=False,
            ),
        )
        # 生成 40 条相互独立的赛道，使每个采集进程都能覆盖足够丰富的
        # 沟槽宽度，同时避免创建过大的地形网格。
        num_rows = 1  # 地形网格行数。
        num_cols = 40  # 地形网格列数，即独立赛道数量。
        max_init_terrain_level = 0  # 所有环境均从第 0 级地形难度开始。
        curriculum = False  # 禁用根据表现自动升降地形难度的课程学习。

    class domain_rand(Go2LeapDistillCfg.domain_rand):
        # 原始跨沟配置没有显式设置 yaw，基类重置逻辑会使用 [-pi, pi]。
        # 前向相机必须始终看见沟槽，因此把初始偏航角限制在 0 附近。
        init_base_rot_range = {
            "roll": [-0.1, 0.1],  # 初始横滚角范围 [rad]。
            "pitch": [-0.1, 0.1],  # 初始俯仰角范围 [rad]。
            "yaw": [-0.1, 0.1],  # 初始偏航角范围 [rad]。
        }
        # 首轮行为克隆（BC）应优先学习跨沟技能，避免数据被重置瞬间的
        # 剧烈运动状态主导；更宽泛的失衡恢复状态留给后续 DAgger 数据。
        init_base_vel_range = {
            "x": [0.0, 0.6],  # 初始前向线速度范围 [m/s]。
            "y": [-0.1, 0.1],  # 初始横向线速度范围 [m/s]。
            "z": [-0.1, 0.1],  # 初始竖直线速度范围 [m/s]。
            "roll": [-0.2, 0.2],  # 绕横滚轴的初始角速度范围 [rad/s]。
            "pitch": [-0.2, 0.2],  # 绕俯仰轴的初始角速度范围 [rad/s]。
            "yaw": [-0.2, 0.2],  # 绕偏航轴的初始角速度范围 [rad/s]。
        }
        # 初始关节位置为默认关节角的 0.9～1.1 倍。
        init_dof_pos_ratio_range = [0.9, 1.1]
        init_dof_vel_range = [-1.0, 1.0]  # 初始关节速度范围 [rad/s]。
        push_robots = False  # 离线蒸馏阶段不施加周期性外力推扰。

    class control(Go2LeapDistillCfg.control):
        # 教师训练所用的 LeggedRobotField 不会预先裁剪关节位置目标。
        # 此处关闭 RobotFieldNoisy 额外增加的预裁剪，以匹配教师采样时的
        # 动力学；最终的电机力矩裁剪仍然有效。
        computer_clip_torque = False

    class termination(Go2LeapDistillCfg.termination):
        # 采集器使用明确的“完成”信号判断成功，并且只保留成功回合。
        # x=3.8 m 比最宽沟槽的远端至少多 0.6 m，可确保机器人已真正越过沟槽。
        timeout_at_finished = True  # 到达成功位置后立即按超时方式结束回合。
        success_pos_x = 3.8  # 判定成功所需的机身 x 坐标阈值 [m]。
        timeout_at_border = True  # 到达赛道边界时结束回合，避免越界运动。


class Go2LeapDistillV1CfgPPO(Go2LeapDistillCfgPPO):
    """使用完整教师示范轨迹进行离线动作蒸馏。"""

    class algorithm(Go2LeapDistillCfgPPO.algorithm):
        using_ppo = False  # 关闭 PPO 损失，仅使用监督式蒸馏损失。
        # 调整 env.num_envs 时，必须同步调整 num_mini_batches。
        # 当 runner.num_steps_per_env=32 时：
        #   32 个环境， 2 个 mini-batch -> 每个 mini-batch 512 条转换
        #   64 个环境， 4 个 mini-batch -> 每个 mini-batch 512 条转换
        #   128 个环境，8 个 mini-batch -> 每个 mini-batch 512 条转换
        #   256 个环境，16 个 mini-batch -> 每个 mini-batch 512 条转换
        #
        # 当前 128 个环境、16 个 mini-batch 的配置，每个 mini-batch 为
        # 256 条转换。它比 128/8 更节省显存，但每个 epoch 会执行更多次
        # 优化器更新。该参数没有对应的命令行覆盖选项，必须在配置中修改。
        # 当目标 mini-batch 大小为 512 时，计算公式为：
        #   num_mini_batches = num_envs * num_steps_per_env / 512
        num_mini_batches = 16
        entropy_coef = 0.0  # 不使用熵奖励，避免在模仿教师时额外鼓励随机探索。
        # False 表示使用教师的确定性推理动作作为标签，而不是从动作分布采样。
        action_labels_from_sample = False
        teacher_act_prob = 0.0  # rollout 时不直接执行教师动作。
        teacher_ac_path = TEACHER_CHECKPOINT  # 教师策略权重文件。
        distillation_loss_coef = 1.0  # 教师—学生动作蒸馏损失的权重。
        # 当前高度扫描与带延迟的相机帧在时间戳上未对齐，因此有意关闭
        # 显式的中间潜变量匹配损失，仅蒸馏最终动作。
        distill_latent_obs_component_mapping = None
        # 不随机重采样循环网络隐状态，保持每条轨迹的时序记忆连续。
        hidden_state_resample_prob = 0.0

    class runner(Go2LeapDistillCfgPPO.runner):
        experiment_name = "distill_leap_go2_v1"  # TensorBoard/日志使用的实验目录名。
        run_name = "Leap_teacher22000_successBC"  # 本次运行名称：成功轨迹行为克隆。
        runner_class_name = "TwoStageRunner"  # 使用支持离线预训练的两阶段运行器。
        pretrain_iterations = -1  # -1 表示持续使用离线数据集进行预训练。
        # 每轮从数据集读取的转换总数为：
        #   env.num_envs * num_steps_per_env
        # 除非重新调整 batch 大小和循环网络训练方式，否则保持为 32。
        num_steps_per_env = 32

        class pretrain_dataset:
            """离线教师示范数据的加载方式。"""

            data_dir = DATASET_DIR  # 成功轨迹数据集目录。
            dataset_loops = -1  # -1 表示数据集耗尽后无限循环。
            random_shuffle_traj_order = True  # 每轮随机打乱轨迹读取顺序。
            keep_latest_n_trajs = 2000  # 最多使用目录中最新的 2000 条轨迹。
            # 起始帧只允许取第 0 帧，从环境重置开始保留完整的循环网络历史。
            starting_frame_range = [0, 1]

        resume = True  # 从已有检查点初始化，而不是完全随机初始化。
        load_run = TEACHER_RUN  # 待加载的教师训练目录。
        checkpoint = 22000  # 加载 model_22000.pt。
        # 将教师的第 0 个编码器（高度图编码器）替换成学生的深度图编码器；
        # 其他兼容模块继续加载教师权重。
        ckpt_manipulator = "replace_encoder0"
        max_iterations = 60000  # 最大训练迭代次数。
        save_interval = 200  # 每 200 次迭代保存一次模型检查点。
        log_interval = 50  # 每 50 次迭代输出一次训练日志。
