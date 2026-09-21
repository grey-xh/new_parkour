import numpy as np
import os
from os import path as osp
from legged_gym.utils.helpers import merge_dict
from legged_gym.envs.a1.a1_field_config import A1FieldCfg, A1FieldCfgPPO

# ===================== Go1 关节角度物理限位（弧度） =====================
# 对应 Go1 真实电机运动范围，用于动作裁剪、关节越界惩罚
go1_const_dof_range = dict(
    Hip_max= 1.047,    # 髋关节最大转角
    Hip_min=-1.047,    # 髋关节最小转角
    Thigh_max= 2.966,  # 大腿关节最大转角
    Thigh_min= -0.663, # 大腿关节最小转角
    Calf_max= -0.837,  # 小腿关节最大转角
    Calf_min= -2.721,  # 小腿关节最小转角
)

# 动作缩放系数：网络输出 * action_scale = 目标关节位置偏移量
go1_action_scale = 0.5

# ===================== Go1 野外行走环境配置类（继承A1野外配置） =====================
class Go1FieldCfg( A1FieldCfg ):
    class env( A1FieldCfg.env ):
        num_envs = 4096  # 并行环境数量，越大训练吞吐越高，显存占用越大

    class init_state( A1FieldCfg.init_state ):
        pos = [0., 0., 0.7]    # 机器人初始基座坐标 [x,y,z]，离地高度0.7m防止初始落地碰撞
        zero_actions = False   # 是否初始化时给零动作；False使用默认中立关节角度

    class sensor( A1FieldCfg.sensor ):
        class proprioception( A1FieldCfg.sensor.proprioception ):
            delay_action_obs = False  # 是否给动作观测添加延迟仿真
            # 动作观测时延随机区间，模拟真实控制器通信延迟；训练难度高可注释关闭
            latency_range = [0.04-0.0025, 0.04+0.0075]

    class terrain( A1FieldCfg.terrain ):
        num_rows = 20    # 地形总排数
        num_cols = 80    # 地形总列数，总环境数量 = rows * cols
        # curriculum = True  # 课程式地形难度递增（用于跳跃、匍匐、斜坡、越障）
        curriculum = False    # 关闭课程学习，仅平地匀速直行训练
        pad_unavailable_info = True

        # 障碍跑道地形参数，继承A1配置并覆盖修改
        BarrierTrack_kwargs = merge_dict(A1FieldCfg.terrain.BarrierTrack_kwargs, dict(
            options= [
                # "jump",    # 跳跃障碍
                # "crawl",    # 低矮匍匐通道
                # "tilt",    # 倾斜坡道
                # "leap",    # 大跨度跨越
            ], # 跑道可选障碍类型，当前为空=普通平直路面
            track_width= 1.6,                # 跑道宽度(m)
            track_block_length= 2.,          # 单段跑道沿x轴长度
            wall_thickness= (0.04, 0.2),     # 墙体厚度随机区间(m)
            wall_height= 0.0,                # 墙高设0，无实体墙体
            add_perlin_noise= True,          # 跑道地面添加柏林噪声起伏
            border_perlin_noise= True,
            border_height= 0.,
            virtual_terrain= False,
            draw_virtual_terrain= True,
            engaging_next_threshold= 1.2,    # 前进多少距离判定进入下一段地形
            engaging_finish_threshold= 0.,
            curriculum_perlin= False,
            no_perlin_threshold= 0.1,
        ))

        # 随机起伏地形柏林噪声参数
        TerrainPerlin_kwargs = dict(
            zScale= [0.08, 0.15],  # 地面高度起伏幅值上下限
            frequency= 10,         # 噪声频率，数值越大起伏越细碎
        )

    class commands( A1FieldCfg.commands ):
        class ranges( A1FieldCfg.commands.ranges ):
            lin_vel_x = [-1.0, 1.0]  # 前向速度指令范围 m/s（前进后退）
            lin_vel_y = [0.0, 0.0]   # 横向速度固定为0，禁止左右横移
            ang_vel_yaw = [0., 0.]  # 偏航角速度固定为0，禁止转向，只直行

    class control( A1FieldCfg.control ):
        stiffness = {'joint': 40.}   # 关节PD控制刚度kp
        damping = {'joint': 0.5}    # 关节PD控制阻尼kd
        action_scale = go1_action_scale  # 动作缩放系数
        torque_limits = [20., 20., 25.] * 4  # 四条腿[髋、大腿、小腿]电机最大扭矩上限
        computer_clip_torque = False  # 是否软件端裁剪扭矩
        motor_clip_torque = False     # 是否开启电机硬件扭矩限幅仿真

    class asset( A1FieldCfg.asset ):
        # Go1 URDF模型路径，使用环境根目录变量拼接
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go1/urdf/go1.urdf"
        sdk_dof_range = go1_const_dof_range  # 绑定机器人实际关节限位

    class termination( A1FieldCfg.termination ):
        roll_kwargs = dict(
            threshold= 1.5,  # 横滚角超过该弧度判定倾倒，重置环境
        )
        pitch_kwargs = dict(
            threshold= 1.5,  # 俯仰角超过该弧度判定倾倒，重置环境
        )

    class domain_rand( A1FieldCfg.domain_rand ):
        class com_range( A1FieldCfg.domain_rand.com_range ):
            x = [-0.2, 0.2]  # 质心x方向随机偏移范围，域随机化提升虚实迁移鲁棒性

        # 环境初始化基座位置随机范围（覆盖A1原有配置）
        init_base_pos_range = merge_dict(A1FieldCfg.domain_rand.init_base_pos_range, dict(
            x= [0.05, 0.6],
        ))
        # 初始化基座姿态随机扰动（翻滚、俯仰初始倾斜）
        init_base_rot_range = dict(
            roll= [-0.75, 0.75],
            pitch= [-0.75, 0.75],
        )
        # 初始化基座线速度、角速度随机扰动
        init_base_vel_range = dict(
            x= [-0.2, 1.5],
            y= [-0.2, 0.2],
            z= [-0.2, 0.2],
            roll= [-1., 1.],
            pitch= [-1., 1.],
            yaw= [-1., 1.],
        )
        init_dof_vel_range = [-5, 5]  # 初始化关节速度随机区间 rad/s

    class rewards( A1FieldCfg.rewards ):
        class scales:
            tracking_ang_vel = 0.05          # 角速度跟踪奖励权重（本配置角速度指令为0）
            tracking_world_vel = 3.           # 全局x方向速度跟踪主奖励权重
            legs_energy_substeps = -2e-5      # 功耗惩罚，抑制过大关节能耗
            exceed_dof_pos_limits = -8e-1     # 关节越位惩罚，防止撞机械限位
            exceed_torque_limits_l1norm = -8e-1 # 扭矩超限惩罚，保护电机
            lin_vel_z = -1.                   # 竖直方向速度惩罚，抑制上下颠簸弹跳
            ang_vel_xy = -0.05                # 横滚俯仰角速度惩罚，抑制晃动
            orientation = -4.                 # 基座姿态倾斜惩罚，维持水平
            dof_acc = -2.5e-7                 # 关节加速度惩罚，动作平滑性约束
            collision = -10.                  # 机身碰撞地面/障碍物强惩罚
            action_rate = -0.1                # 相邻动作变化量惩罚，抑制剧烈抖动
            delta_torques = -1e-7             # 扭矩变化率惩罚，电机输出更平滑
            torques = -1.e-5                  # 总扭矩能耗正则惩罚
            yaw_abs = -0.8                    # 偏航角偏移惩罚，保证直线前进不跑偏
            lin_pos_y = -0.8                  # y方向位置偏移惩罚，防止横向漂移
            hip_pos = -0.4                    # 髋关节偏离中立位置惩罚
            dof_error = -0.04                 # 关节位置偏差正则约束
        soft_dof_pos_limit = 0.8  # 软限位系数，提前给靠近机械限位施加惩罚
        max_contact_force = 200.0 # 单足最大接触力阈值，超限触发碰撞惩罚

    class normalization( A1FieldCfg.normalization ):
        dof_pos_redundancy = 0.2  # 关节安全余量，避免动作刚好顶死机械极限
        clip_actions_method = "hard"  # 硬裁剪动作输出，防止目标关节角度超物理范围
        clip_actions_low = []   # 各关节动作下限（归一化网络输出空间）
        clip_actions_high = []  # 各关节动作上限
        # 遍历四条腿髋关节、大腿、小腿，逐关节计算动作裁剪上下限
        for sdk_joint_name, sim_joint_name in zip(
            ["Hip", "Thigh", "Calf"] * 4,
            [ # 仿真内关节顺序：前左、前右、后左、后右 髋-大腿-小腿
                "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
                "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
                "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
                "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            ],
        ):
            # 下限 = (关节最小限位 + 安全余量 - 默认中立角度) / 动作缩放系数
            clip_actions_low.append( (go1_const_dof_range[sdk_joint_name + "_min"] + dof_pos_redundancy - A1FieldCfg.init_state.default_joint_angles[sim_joint_name]) / go1_action_scale )
            # 上限 = (关节最大限位 - 安全余量 - 默认中立角度) / 动作缩放系数
            clip_actions_high.append( (go1_const_dof_range[sdk_joint_name + "_max"] - dof_pos_redundancy - A1FieldCfg.init_state.default_joint_angles[sim_joint_name]) / go1_action_scale )
        # 循环临时变量清理
        del dof_pos_redundancy, sdk_joint_name, sim_joint_name

    class sim( A1FieldCfg.sim ):
        # 机身测点配置：用于计算碰撞、接触力、姿态扰动等，坐标系为对应连杆局部坐标系
        body_measure_points = {
            "base": dict(
                x= [i for i in np.arange(-0.2, 0.31, 0.03)],
                y= [-0.08, -0.04, 0.0, 0.04, 0.08],
                z= [i for i in np.arange(-0.061, 0.071, 0.03)],
                transform= [0., 0., 0.005, 0., 0., 0.], # 局部平移+旋转偏移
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

# 日志根目录路径定位
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

# ===================== PPO 算法超参数配置类 =====================
class Go1FieldCfgPPO( A1FieldCfgPPO ):
    class algorithm( A1FieldCfgPPO.algorithm ):
        entropy_coef = 0.0    # 熵正则系数，0=关闭探索熵奖励，确定性更强
        clip_min_std = 0.2    # 策略最小方差下限，防止方差坍缩至0

    class policy( A1FieldCfgPPO.policy ):
        mu_activation = None # 策略网络输出不额外激活，依靠环境硬裁剪限制动作范围

    class runner( A1FieldCfgPPO.runner ):
        experiment_name = "field_go1"  # 总实验名，日志文件夹顶层名称
        resume = False                 # 是否从已有模型断点续训
        load_run = None                # 续训时指定加载的运行文件夹路径
        
        # 自动拼接run_name，把关键超参数编码进文件夹名，方便区分不同实验
        run_name = "".join(["WalkForward",
        ("_pEnergySubsteps" + np.format_float_scientific(-Go1FieldCfg.rewards.scales.legs_energy_substeps, trim= "-", exp_digits= 1) if getattr(Go1FieldCfg.rewards.scales, "legs_energy_substeps", 0.0) != 0.0 else ""),
        ("_rTrackVel" + np.format_float_scientific(Go1FieldCfg.rewards.scales.tracking_world_vel, precision=1, exp_digits=1, trim="-") if getattr(Go1FieldCfg.rewards.scales, "tracking_world_vel", 0.0) != 0.0 else ""),
        ("_pWorldVel" + np.format_float_scientific(-Go1FieldCfg.rewards.scales.world_vel_l2norm, precision=1, exp_digits=1, trim="-") if getattr(Go1FieldCfg.rewards.scales, "world_vel_l2norm", 0.0) != 0.0 else ""),
        ("_aScale{:d}{:d}{:d}".format(
                int(Go1FieldCfg.control.action_scale[0] * 10),
                int(Go1FieldCfg.control.action_scale[1] * 10),
                int(Go1FieldCfg.control.action_scale[2] * 10),
            ) if isinstance(Go1FieldCfg.control.action_scale, (tuple, list)) \
            else "_aScale{:.1f}".format(Go1FieldCfg.control.action_scale)
        ),
        ("_actionClip" + Go1FieldCfg.normalization.clip_actions_method if getattr(Go1FieldCfg.normalization, "clip_actions_method", None) is not None else ""),
        ("_from" + "_".join(load_run.split("/")[-1].split("_")[:2]) if resume else "_noResume"),
        ])
        max_iterations = 20000  # PPO最大迭代总步数
        save_interval = 500     # 每迭代500轮自动保存一次模型checkpoint
