""" Unitree Go2 四足机器人基础配置文件（粗糙地形行走训练）
包含：机器人关节限位、仿真环境、地形、控制、奖励、域随机、PPO算法全套参数
适配 legged_gym + IsaacGym 仿真框架
"""
import numpy as np
import os.path as osp

# 引入四足机器人基类配置
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# 全局动作缩放系数：网络输出动作 × 该系数作为实际关节目标位置
go2_action_scale = 0.5

# Go2 各关节角度物理限位（弧度），用于软硬限位判定
go2_const_dof_range = dict(
    Hip_max= 1.0472,                # 髋关节最大转角
    Hip_min= -1.0472,               # 髋关节最小转角
    Front_Thigh_max= 3.4907,        # 前大腿最大转角
    Front_Thigh_min= -1.5708,       # 前大腿最小转角
    Rear_Thingh_max= 4.5379,        # 后大腿最大转角
    Rear_Thingh_min= -0.5236,       # 后大腿最小转角
    Calf_max= -0.83776,             # 小腿最大转角
    Calf_min= -2.7227,              # 小腿最小转角
)

class Go2RoughCfg(LeggedRobotCfg):
    """Go2 粗糙地形环境总配置类，继承四足机器人基类配置"""
    class env:
        num_envs = 4096                # 并行仿真环境数量（8G显存极易OOM，可下调至256/512）
        num_observations = None        # 不手动固定观测维度，由 obs_components 自动拼接计算
        num_privileged_obs = None      # 特权观测同理自动生成

        use_lin_vel = False            # 线速度是否单独特殊处理，由观测组件自行管理
        num_actions = 12               # 动作维度：Go2共12个驱动关节
        send_timeouts = True           # 回合超时信号传入PPO算法，辅助优势函数计算
        episode_length_s = 20          # 单个环境最大回合时长（秒）

        # 策略网络输入观测项列表
        obs_components = [
            "lin_vel",                  # 机体坐标系线速度
            "ang_vel",                  # 机体角速度
            "projected_gravity",        # 重力在机体坐标系投影（判断俯仰翻滚姿态）
            "commands",                 # 目标速度指令
            "dof_pos",                  # 当前所有关节位置
            "dof_vel",                  # 当前所有关节速度
            "last_actions",             # 上一步网络输出动作
            "height_measurements",      # 前方地形高度探测采样点
        ]

    class sensor:
        """传感器相关配置，主要模拟本体感知延迟"""
        class proprioception:
            # 参与本体延迟仿真的观测分量
            obs_components = ["ang_vel", "projected_gravity", "commands", "dof_pos", "dof_vel"]
            latency_range = [0.005, 0.045]  # 传感器延迟随机范围（单位：秒）
            latency_resampling_time = 5.0   # 每隔该时长重新随机一次延迟值

    class terrain:
        """地形生成配置（柏林噪声起伏地形）"""
        selected = "TerrainPerlin"     # 选择地形生成器：Perlin噪声随机起伏地形
        mesh_type = None               # 不使用三角网格，采用高度场高度图模式
        measure_heights = True         # 开启前方地形高度采样观测

        # 机身前方高度探测点x/y坐标范围，均匀打点采样
        measured_points_x = [i for i in np.arange(-0.5, 1.51, 0.1)]
        measured_points_y = [i for i in np.arange(-0.5, 0.51, 0.1)]

        horizontal_scale = 0.025       # 地形水平方向分辨率(m)
        vertical_scale = 0.005         # 地形高度方向缩放系数(m)
        border_size = 5                 # 整体地形外围空白边界宽度(m)
        curriculum = False             # 关闭地形难度自动递增课程学习
        static_friction = 1.0          # 地面静摩擦系数
        dynamic_friction = 1.0         # 地面动摩擦系数
        restitution = 0.               # 碰撞恢复系数（无弹性）

        max_init_terrain_level = 5     # 初始化地形最大难度等级
        terrain_length = 4.            # 单块地形区块长度
        terrain_width = 4.             # 单块地形区块宽度
        num_rows= 16                   # 地形行数 = 难度等级数量
        num_cols = 16                  # 地形列数 = 同难度下不同地形样式数量
        slope_treshold = 1.            # 坡度判定阈值

        # 柏林噪声地形细节参数
        TerrainPerlin_kwargs = dict(
            zScale= 0.07,              # 地形整体起伏幅度
            frequency= 10,             # 起伏细碎程度，数值越大凹凸越密集
        )

    class commands(LeggedRobotCfg.commands):
        """机器人目标速度指令配置"""
        heading_command = False        # 不单独控制朝向，仅控制偏航角速度
        resampling_time = 5            # 每隔5秒重新随机一组速度指令
        lin_cmd_cutoff = 0.2           # 线速度指令平滑滤波系数
        ang_cmd_cutoff = 0.2           # 角速度指令平滑滤波系数

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.5]    # 前后向目标线速度范围(m/s)
            lin_vel_y = [-1., 1.]      # 左右向目标线速度范围(m/s)
            ang_vel_yaw = [-2., 2.]    # 偏航转向角速度范围(rad/s)

    class init_state(LeggedRobotCfg.init_state):
        """环境重置时机器人初始位姿与关节角度"""
        pos = [0., 0., 0.5]            # 初始世界坐标[x,y,z]

        # 12关节默认初始角度（仿真站立初始姿态，顺序对应驱动关节定义）
        default_joint_angles = {
            "FL_hip_joint": 0.1,
            "FL_thigh_joint": 0.7,
            "FL_calf_joint": -1.5,
            "FR_hip_joint": -0.1,
            "FR_thigh_joint": 0.7,
            "FR_calf_joint": -1.5,
            "RL_hip_joint": 0.1,
            "RL_thigh_joint": 1.0,
            "RL_calf_joint": -1.5,
            "RR_hip_joint": -0.1,
            "RR_thigh_joint": 1.0,
            "RR_calf_joint": -1.5,
        }

    class control(LeggedRobotCfg.control):
        """PD位置控制参数"""
        stiffness = {'joint': 40.}     # 关节PD刚度Kp
        damping = {'joint': 1.}        # 关节PD阻尼Kd
        action_scale = go2_action_scale# 网络输出动作缩放
        computer_clip_torque = False   # 不在仿真侧限制输出扭矩
        motor_clip_torque = True       # 开启电机扭矩饱和限幅

    class asset(LeggedRobotCfg.asset):
        """机器人URDF模型、碰撞、关节属性配置"""
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'  # URDF路径
        name = "go2"
        foot_name = "foot"                                 # 足端连杆名称
        front_hip_names = ["FL_hip_joint", "FR_hip_joint"] # 前髋关节列表
        rear_hip_names = ["RL_hip_joint", "RR_hip_joint"]  # 后髋关节列表
        penalize_contacts_on = ["thigh", "calf"]           # 大腿、小腿触地施加碰撞惩罚
        terminate_after_contacts_on = ["base"]             # 机身直接触地判定摔倒，终止回合
        sdk_dof_range = go2_const_dof_range                # 绑定关节角度限位
        dof_velocity_override = 35.                       # 关节最大速度上限

    class termination:
        """回合提前终止判定条件（摔倒/异常即reset）"""
        termination_terms = [
            "roll",         # 翻滚角超限
            "pitch",        # 俯仰角超限
        ]

        roll_kwargs = dict(
            threshold= 3.0, # 翻滚角阈值(rad)，超过判定摔倒
        )
        pitch_kwargs = dict(
            threshold= 3.0, # 俯仰角阈值(rad)，跳跃场景放宽阈值
        )

    class domain_rand(LeggedRobotCfg.domain_rand):
        """领域随机化：随机物理参数提升仿真到真机泛化性"""
        randomize_com = True            # 随机机身质心位置
        class com_range:
            x = [-0.2, 0.2]
            y = [-0.1, 0.1]
            z = [-0.05, 0.05]

        randomize_motor = True         # 随机电机出力增益
        leg_motor_strength_range = [0.8, 1.2]

        randomize_base_mass = True     # 随机机身附加质量
        added_mass_range = [1.0, 3.0]

        randomize_friction = True      # 随机地面摩擦系数
        friction_range = [0., 2.]

        init_base_pos_range = dict(    # 重置时初始位置随机偏移
            x= [0.05, 0.6],
            y= [-0.25, 0.25],
        )
        init_base_rot_range = dict(     # 重置时初始姿态随机倾斜
            roll= [-0.75, 0.75],
            pitch= [-0.75, 0.75],
        )
        init_base_vel_range = dict(     # 重置时初始速度随机扰动
            x= [-0.2, 1.5],
            y= [-0.2, 0.2],
            z= [-0.2, 0.2],
            roll= [-1., 1.],
            pitch= [-1., 1.],
            yaw= [-1., 1.],
        )
        init_dof_vel_range = [-5, 5]    # 初始关节速度随机范围

        push_robots = True              # 开启周期性侧向推机器人扰动
        max_push_vel_xy = 0.5          # 推力等效最大速度扰动
        push_interval_s = 2            # 推机器人时间间隔

    class rewards(LeggedRobotCfg.rewards):
        """奖励函数权重配置，引导行走行为"""
        class scales:
            tracking_lin_vel = 1.               # 正向奖励：跟踪目标线速度
            tracking_ang_vel = 1.              # 正向奖励：跟踪目标角速度
            energy_substeps = -2e-5            # 惩罚：电机总功耗过大
            stand_still = -2.                  # 惩罚：长时间静止不动
            dof_error_named = -1.              # 惩罚：四条髋关节偏离默认姿态
            dof_error = -0.01                  # 惩罚：所有关节整体偏离参考姿态
            # 硬件安全类惩罚
            exceed_dof_pos_limits = -0.4       # 惩罚：关节位置接近硬限位
            exceed_torque_limits_l1norm = -0.4 # 惩罚：扭矩接近上限
            dof_vel_limits = -0.4              # 惩罚：关节超速

        dof_error_names = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"]
        only_positive_rewards = False       # 允许负奖励，更利于约束优化
        soft_dof_vel_limit = 0.9            # 关节速度软限位比例（相对最大速度）
        soft_dof_pos_limit = 0.9            # 关节位置软限位比例
        soft_torque_limit = 0.9             # 扭矩软限位比例

    class normalization(LeggedRobotCfg.normalization):
        """观测归一化配置，稳定训练"""
        class obs_scales(LeggedRobotCfg.normalization.obs_scales):
            lin_vel = 1.
        height_measurements_offset = -0.2   # 高度观测偏移，抵消机身基准高度
        clip_actions_method = None          # 不在外部裁剪动作，由策略自主学习限幅

    class noise(LeggedRobotCfg.noise):
        add_noise = False                   # 关闭观测高斯噪声（可打开提升鲁棒性）

    class viewer(LeggedRobotCfg.viewer):
        """可视化窗口相机初始参数"""
        pos = [-1., -1., 0.4]               # 相机世界坐标
        lookat = [0., 0., 0.3]              # 相机注视点

    class sim(LeggedRobotCfg.sim):
        """机身穿透检测采样点配置（用于碰撞/穿透惩罚计算）"""
        body_measure_points = { # 采样点坐标基于对应连杆局部坐标系
            "base": dict(
                x= [i for i in np.arange(-0.24, 0.41, 0.03)],
                y= [-0.08, -0.04, 0.0, 0.04, 0.08],
                z= [i for i in np.arange(-0.061, 0.071, 0.03)],
                transform= [0., 0., 0.005, 0., 0., 0.],
            ),
            "thigh": dict(
                x= [
                    -0.16, -0.158, -0.156, -0.154, -0.152,
                    -0.15, -0.145, -0.14, -0.135, -0.13, -0.125, -0.12, -0.115, -0.11, -0.105, -0.1, -0.095, -0.09, -0.085, -0.08, -0.075, -0.07, -0.065, -0.05,
                    0.0, 0.05, 0.1,
                ],
                y= [-0.015, -0.01, 0.0, -0.01, 0.015],
                z= [-0.03, -0.015, 0.0, 0.015],
                transform= [0., 0., -0.1,   0., 1.57079632679, 0.],
            ),
            "calf": dict(
                x= [i for i in np.arange(-0.13, 0.111, 0.03)],
                y= [-0.015, 0.0, 0.015],
                z= [-0.015, 0.0, 0.015],
                transform= [0., 0., -0.11,   0., 1.57079632679, 0.],
            ),
        }

# 训练日志根目录自动拼接
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

class Go2RoughCfgPPO(LeggedRobotCfgPPO):
    """PPO强化学习算法配置类（含网络结构、优化器、训练调度）"""
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01             # 策略熵系数，鼓励探索避免过早收敛
        clip_min_std = 0.2              # 策略高斯分布最小标准差下限
        learning_rate = 1e-4            # 优化器学习率
        optimizer_class_name = "AdamW"  # 优化器类型

    class policy(LeggedRobotCfgPPO.policy):
        # 速度估计器模块配置（估计机体线速度，弥补真实传感器缺失）
        estimator_obs_components = [
            "ang_vel",
            "projected_gravity",
            "commands",
            "dof_pos",
            "dof_vel",
            "last_actions",
        ]
        estimator_target_components = ["lin_vel"]  # 估计目标：机体线速度
        replace_state_prob = 1.0                   # 训练时用估计值完全替换观测真值

        class estimator_kwargs:
            hidden_sizes = [128, 64]    # 估计器两层隐藏层维度
            nonlinearity = "CELU"       # 激活函数

        # 高度图编码器配置（提取地形特征送入critic）
        encoder_component_names = ["height_measurements"]
        encoder_class_name = "MlpModel"
        class encoder_kwargs:
            hidden_sizes = [128, 64]
            nonlinearity = "CELU"
        encoder_output_size = 32               # 编码器输出特征维度
        critic_encoder_component_names = ["height_measurements"]

        init_noise_std = 0.5                   # 策略初始化标准差
        rnn_type = 'gru'                       # 循环策略使用GRU时序网络
        mu_activation = None                   # 策略均值输出不额外激活

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = "EncoderStateAcRecurrent" # 带编码器+循环策略类
        algorithm_class_name = "EstimatorPPO"          # 带速度估计器的PPO变种
        experiment_name = "rough_go2"                  # 实验总名称

        resume = False                      # 是否断点续训
        load_run = None                     # 续训模型路径，不续训置空

        # 自动拼接实验名，记录关键超参数便于区分不同实验
        run_name = "".join(["Go2Rough",
            ("_pEnergy" + np.format_float_scientific(Go2RoughCfg.rewards.scales.energy_substeps, precision= 1, trim= "-") if Go2RoughCfg.rewards.scales.energy_substeps != 0 else ""),
            ("_pDofErr" + np.format_float_scientific(Go2RoughCfg.rewards.scales.dof_error, precision= 1, trim= "-") if Go2RoughCfg.rewards.scales.dof_error != 0 else ""),
            ("_pDofErrN" + np.format_float_scientific(Go2RoughCfg.rewards.scales.dof_error_named, precision= 1, trim= "-") if Go2RoughCfg.rewards.scales.dof_error_named != 0 else ""),
            ("_pStand" + np.format_float_scientific(Go2RoughCfg.rewards.scales.stand_still, precision= 1, trim= "-") if Go2RoughCfg.rewards.scales.stand_still != 0 else ""),
            ("_noResume" if not resume else "_from" + "_".join(load_run.split("/")[-1].split("_")[:2])),
        ])

        max_iterations = 2000        # 总训练迭代轮数
        save_interval = 2000        # 每迭代多少轮保存一次模型
        log_interval = 100           # 每迭代多少轮打印日志、记录wandb指标
