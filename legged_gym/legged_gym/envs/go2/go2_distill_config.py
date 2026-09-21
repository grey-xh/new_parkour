""" 知识蒸馏配置文件：将 Go2 跑酷教师策略蒸馏到仅依赖视觉+本体感知的学生策略

蒸馏流程：
  教师策略（特权观测：本体感知 + 高度扫描）→ 打动作标签 → 学生策略（仅深度图 + 本体感知）

与 Go1/A1 蒸馏的区别：
  - Go1 使用 ActorCriticClimbMutex（多专家架构，每个技能独立子策略）
  - Go2 使用 EncoderStateAcRecurrent（单一统一教师策略，处理所有地形）
  - Go2 学生策略包含 线速度估计器（Estimator），用于补偿缺失的 lin_vel 观测
"""
import numpy as np
from os import path as osp
from collections import OrderedDict
from datetime import datetime

from legged_gym.utils.helpers import merge_dict
from legged_gym.envs.go2.go2_field_config import Go2FieldCfg, Go2FieldCfgPPO, Go2RoughCfgPPO

# ===================== 多进程开关 =====================
# True: 地形使用少量大块（num_rows=4, num_cols=1），适合分布式多进程并行采样
# False: 地形使用大量小块（num_rows=10, num_cols=20），适合单进程训练
multi_process_ = True

# ===================== 环境配置（学生策略的观测空间和交互环境）=====================
class Go2DistillCfg( Go2FieldCfg ):
    class env( Go2FieldCfg.env ):
        num_envs = 256  # 并行环境数量，蒸馏阶段通常用较少环境 + DAgger 数据集

        # 学生观测组件：仅深度图 + 本体感知（无机身线速度 lin_vel，模拟真实部署条件）
        obs_components = [
            "lin_vel",             # 机身线速度 [3维]
            "ang_vel",             # 机身角速度 [3维]
            "projected_gravity",   # 重力投影方向 [3维]
            "commands",            # 运动指令 [3维]：lin_vel_x, lin_vel_y, ang_vel_yaw
            "dof_pos",             # 关节位置 [12维]
            "dof_vel",             # 关节速度 [12维]
            "last_actions",        # 上一帧动作 [12维]
            "forward_depth",       # 前向深度图 [48x64]
        ]

        # 特权观测组件：教师策略和 Critic 可访问的完整状态
        privileged_obs_components = [
            "lin_vel",              # 线速度（学生无法直接获取，需要 Estimator 估算）
            "ang_vel",              # 角速度
            "projected_gravity",    # 重力投影
            "commands",             # 运动指令
            "dof_pos",              # 关节位置
            "dof_vel",              # 关节速度
            "last_actions",         # 上一帧动作
            "height_measurements",  # 高度扫描图 [21x11]：机身周围地形高度采样，教师关键特权信息
        ]

    # ===================== 地形配置 =====================
    class terrain( Go2FieldCfg.terrain ):
        if multi_process_:
            num_rows = 4    # 多进程模式：每进程4行地形
            num_cols = 1    # 每进程1列，由多进程分别采样
        else:
            num_rows = 10   # 单进程模式：10行
            num_cols = 20   # 20列 = 200个独立地形环境

        curriculum = False  # 蒸馏阶段关闭课程学习，使用固定难度

        # 障碍赛道参数：继承 Go2FieldCfg 的 10 种障碍，仅调整跨越(leap)参数
        BarrierTrack_kwargs = merge_dict(Go2FieldCfg.terrain.BarrierTrack_kwargs, dict(
            leap= dict(
                length= [0.05, 0.8],     # 跨越距离范围 [m]
                depth= [0.5, 0.8],       # 障碍物纵深 [m]
                height= 0.15,            # 预期跨越高度（低于 Go2FieldCfg 的 0.2m）
                fake_offset= 0.1,        # 虚增偏移量，让视觉观测到的间隙比实际更大
            ),
        ))

    # ===================== 前向深度相机配置 =====================
    class sensor( Go2FieldCfg.sensor ):
        class forward_camera:
            obs_components = ["forward_depth"]                 # 该相机产生深度图观测
            resolution = [int(480/4), int(640/4)]              # 原始分辨率 1/4 下采样 = [120, 160]
            position = dict(
                mean= [0.24, -0.0175, 0.12],                   # 相机在 base_link 下的平均位置 [x, y, z]
                std= [0.01, 0.0025, 0.03],                     # 位置随机噪声（域随机化）
            )
            rotation = dict(
                lower= [-0.1, 0.37, -0.1],                     # 旋转角下限 [roll, pitch, yaw] rad
                upper= [0.1, 0.43, 0.1],                       # 旋转角上限，pitch≈21°~25° 下俯
            )
            resized_resolution = [48, 64]                       # 经裁剪和缩放后的最终分辨率
            output_resolution = [48, 64]                        # 输出给网络的深度图尺寸
            horizontal_fov = [86, 90]                           # 水平视场角范围 [度]（域随机化）
            crop_top_bottom = [int(48/4), 0]                    # 顶部裁切 12 像素（去掉天空区域）
            crop_left_right = [int(28/4), int(36/4)]            # 左右各裁切 7/9 像素
            near_plane = 0.05                                   # 近平面距离 [m]
            depth_range = [0.0, 3.0]                            # 深度值范围 [m]（3m 比 Go1 的 2m 更远）

            # 相机延迟模拟（Go2 使用 USB 3.0，延迟比 Go1 的 D435i USB 2.0 低）
            latency_range = [0.08, 0.142]                       # 延迟随机范围 [s]（Go1 为 0.25~0.30s）
            latency_resampling_time = 5.0                        # 延迟重采样周期 [s]
            refresh_duration = 1/10                              # 相机帧率 10Hz

    # ===================== 运动指令配置 =====================
    class commands( Go2FieldCfg.commands ):
        lin_cmd_cutoff = 0.2    # 低于此速度的线速度指令视为停止
        class ranges( Go2FieldCfg.commands.ranges ):
            lin_vel_x = [-0.6, 2.0]  # x 轴线速度范围：允许后退 0.6m/s，前进最高 2.0m/s

        # 基于目标的指令模式：不以固定速度指令跟踪，而以目标位置为引导
        is_goal_based = True
        class goal_based:
            # x_ratio = None 表示 x 方向速度从 lin_vel_x 范围随机采样
            x_ratio = None
            y_ratio = 1.2              # y 方向偏移比例
            yaw_ratio = 0.8            # 偏航角比例
            follow_cmd_cutoff = True    # 低于 lin_cmd_cutoff 时停止前进
            x_stop_by_yaw_threshold = 1.  # 偏航超过 1 rad 时停止 x 轴运动 [rad]

    # ===================== 观测归一化 =====================
    class normalization( Go2FieldCfg.normalization ):
        class obs_scales( Go2FieldCfg.normalization.obs_scales ):
            forward_depth = 1.0  # 深度图缩放系数（1.0 即不缩放，保留原始米制深度）

    # ===================== 观测噪声配置（模拟真实传感器）=====================
    class noise( Go2FieldCfg.noise ):
        add_noise = False  # 蒸馏阶段默认关闭噪声（与 Go2FieldCfg 一致）

        class noise_scales( Go2FieldCfg.noise.noise_scales ):
            forward_depth = 0.0  # 深度图不加噪声
            # 本体感知噪声标准差（即使 add_noise=False，这些数值仍定义了噪声规模）
            commands = 0.1
            lin_vel = 0.1
            ang_vel = 0.1
            projected_gravity = 0.02
            dof_pos = 0.02
            dof_vel = 0.2
            last_actions = 0.

        # 立体深度相机噪声模拟参数
        class forward_depth:
            stereo_min_distance = 0.175         # 立体匹配最小可靠距离 [m]
            stereo_far_distance = 1.2           # 超过此距离噪声方差增大
            stereo_far_noise_std = 0.08         # 远距离深度噪声标准差 [m]
            stereo_near_noise_std = 0.02        # 近距离深度噪声标准差 [m]
            stereo_full_block_artifacts_prob = 0.008  # 整块深度缺失伪影概率
            stereo_full_block_values = [0.0, 0.25, 0.5, 1., 3.]  # 伪影填充值候选集 [m]
            stereo_full_block_height_mean_std = [62, 1.5]        # 伪影块高度（均值, 标准差）[像素]
            stereo_full_block_width_mean_std = [3, 0.01]         # 伪影块宽度（均值, 标准差）[像素]
            stereo_half_block_spark_prob = 0.02                  # 半块噪点概率
            stereo_half_block_value = 3000                       # 半块填充值（极大值→无穷远）
            sky_artifacts_prob = 0.0001                          # 天空伪影概率
            sky_artifacts_far_distance = 2.                       # 超过此距离视为天空 [m]
            sky_artifacts_values = [0.6, 1., 1.2, 1.5, 1.8]     # 天空伪影值候选集 [m]
            sky_artifacts_height_mean_std = [2, 3.2]             # 天空伪影区域高度
            sky_artifacts_width_mean_std = [2, 3.2]              # 天空伪影区域宽度

    # ===================== 课程学习参数 =====================
    class curriculum:
        no_moveup_when_fall = False  # 摔倒后是否阻止地形难度提升（蒸馏阶段允许提升）

    # ===================== 仿真配置 =====================
    class sim( Go2FieldCfg.sim ):
        no_camera = False  # 必须开启相机渲染（学生依赖深度图）

# ===================== PPO 蒸馏训练配置 =====================
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

class Go2DistillCfgPPO( Go2FieldCfgPPO ):
    # ===================== 算法超参数 =====================
    class algorithm( Go2FieldCfgPPO.algorithm ):
        entropy_coef = 0.0               # 熵系数为 0：蒸馏阶段关闭策略探索，鼓励模仿教师
        using_ppo = False                # 关闭 PPO loss（纯蒸馏模式，仅用 distillation loss）
        num_learning_epochs = 8          # 每轮数据学习的 epoch 数（蒸馏比 PPO 需要更多 epoch）
        num_mini_batches = 2             # mini-batch 切分数量
        distill_target = "l1"            # 蒸馏损失类型：L1 范数（教师动作 vs 学生动作均值）
        learning_rate = 3e-4             # 学习率
        optimizer_class_name = "AdamW"   # 优化器：AdamW（带权重衰减的 Adam）
        teacher_act_prob = 0.            # 环境交互时使用教师动作的概率 = 0：完全由学生探索
        distillation_loss_coef = 1.0     # 蒸馏损失系数
        action_labels_from_sample = False  # False: 用 act_inference（确定性）打标签；True: 用 act（采样）

        # 教师策略：单一 EncoderStateAcRecurrent 统一处理所有技能
        teacher_policy_class_name = "EncoderStateAcRecurrent"

        # 教师模型路径（占位符，需用户填入实际的统一 Oracle 策略路径）
        teacher_ac_path = osp.join(logs_root, "field_go2",
            "Jun04_10-20-30",
            "model_40000.pt"
            # "{The latest model filename in the directory}"
        )

        # 教师策略网络结构配置
        class teacher_policy( Go2FieldCfgPPO.policy ):
            # 教师观测维度计算：48（本体感知）+ 21*11=231（高度扫描图）= 279 维
            num_actor_obs = 48 + 21 * 11
            num_critic_obs = 48 + 21 * 11
            num_actions = 12       # 12 个关节的动作输出

            # 教师观测分段定义（用于按名称索引各观测组件）
            obs_segments = OrderedDict([
                ("lin_vel", (3,)),              # 线速度
                ("ang_vel", (3,)),              # 角速度
                ("projected_gravity", (3,)),    # 重力投影
                ("commands", (3,)),             # 运动指令
                ("dof_pos", (12,)),             # 关节位置
                ("dof_vel", (12,)),             # 关节速度
                ("last_actions", (12,)),        # 上一帧动作（至此累计 3+3+3+3+12+12+12 = 48）
                ("height_measurements", (1, 21, 11)),  # 高度扫描图（二维空间采样）
            ])

    # ===================== 学生策略网络配置 =====================
    class policy( Go2RoughCfgPPO.policy ):
        # Go2 学生策略继承自 Go2RoughCfgPPO.policy（非 Go2FieldCfgPPO.policy）
        # 原因：蒸馏阶段需要不同的网络结构

        # --- 线速度估计器（Estimator）---
        # 学生无法直接获取 lin_vel，需要从其他本体感知中预测
        estimator_obs_components = [
            "ang_vel",             # 角速度 [3维]
            "projected_gravity",   # 重力投影 [3维]
            "commands",            # 运动指令 [3维]
            "dof_pos",             # 关节位置 [12维]
            "dof_vel",             # 关节速度 [12维]
            "last_actions",        # 上一帧动作 [12维]
        ]  # 输入合计：3+3+3+12+12+12 = 45 维
        estimator_target_components = ["lin_vel"]  # 估计目标：线速度 [3维]
        replace_state_prob = 1.0  # 训练时以 100% 概率用估计值替换真实 lin_vel（模拟部署条件）

        class estimator_kwargs:
            hidden_sizes = [128, 64]  # 估计器 MLP 隐藏层大小
            nonlinearity = "CELU"     # 激活函数：CELU（Continuously differentiable ELU）

        # --- 视觉编码器（Depth Encoder）---
        # 将前向深度图 [48x64] 编码为低维潜在向量
        encoder_component_names = ["forward_depth"]  # 编码对象：深度图
        encoder_class_name = "Conv2dHeadModel"       # 2D 卷积编码器
        class encoder_kwargs:
            channels = [16, 32, 32]           # 各层输出通道数（3层卷积）
            kernel_sizes = [5, 4, 3]          # 各层卷积核大小
            strides = [2, 2, 1]               # 各层步长（前两层下采样 2x，最后一层保持）
            hidden_sizes = [128]              # 卷积后的全连接层
            use_maxpool = True                # 使用最大池化
            nonlinearity = "LeakyReLU"        # 激活函数：LeakyReLU（保留负值梯度流）

        # --- 特权信息编码器（Critic Encoder）---
        # 将特权高度扫描图编码为 Critic 使用的潜在向量
        critic_encoder_component_names = ["height_measurements"]  # 编码对象：高度扫描图 [21x11]
        critic_encoder_class_name = "MlpModel"                    # MLP 编码器
        class critic_encoder_kwargs:
            hidden_sizes = [128, 64]  # MLP 隐藏层
            nonlinearity = "CELU"     # 激活函数

        encoder_output_size = 32      # 视觉编码器输出维度（32维潜在向量）

        init_noise_std = 0.1          # 策略初始噪声标准差（探索程度）

    # ===================== 训练运行器配置 =====================
    if multi_process_:
        runner_class_name = "TwoStageRunner"  # 多进程模式：两阶段运行器（预训练 + 在线蒸馏）

    class runner( Go2FieldCfgPPO.runner ):
        policy_class_name = "EncoderStateAcRecurrent"   # 学生策略：编码器+状态估计+循环网络
        algorithm_class_name = "EstimatorTPPO"          # 算法：TPPO + 状态估计器损失
        experiment_name = "distill_go2"                 # 实验名称（日志根目录）
        num_steps_per_env = 32                           # 每个环境每次 rollout 的步数

        if multi_process_:
            pretrain_iterations = -1  # -1 表示无限使用 DAgger 数据集进行预训练

            # DAgger 预训练数据集配置
            class pretrain_dataset:
                # 存放教师 rollout 轨迹的临时目录（占位符，需要替换为实际路径）
                # data_dir = "{A temporary directory to store collected trajectory}"
                data_dir = "/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/go2_distill_trajs"
                dataset_loops = -1               # -1 表示无限循环数据集
                random_shuffle_traj_order = True  # 随机打乱轨迹顺序
                keep_latest_n_trajs = 1500        # 保留最新的 1500 条轨迹（旧轨迹自动清除）
                starting_frame_range = [0, 50]    # 每条轨迹的起始帧随机偏移范围

        # --- 断点续训 ---
        resume = True  # 从已有模型继续训练
        load_run = osp.join(logs_root, "field_go2",
            # "{Your trained oracle parkour model directory}",
            "Jun04_10-20-30",
        )
        # ckpt 操作器：从 field_go2 的 Oracle 模型加载时，替换或保留 encoder 层
        ckpt_manipulator = "replace_encoder0" if "field_go2" in load_run else None

        # --- 自动生成运行名称（包含技能数量 + 来源标识）---
        run_name = "".join(["Go2_",
            ("{:d}skills".format(len(Go2DistillCfg.terrain.BarrierTrack_kwargs["options"]))),
            ("_noResume" if not resume else "_from" + "_".join(load_run.split("/")[-1].split("_")[:2])),
        ])

        # --- 训练参数 ---
        max_iterations = 60000   # 最大迭代次数
        log_interval = 100        # 每 100 轮打印日志
