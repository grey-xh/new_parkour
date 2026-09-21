"""
Go2JumpCfg：Unitree Go2 跨越沟壑跳跃专项训练配置
继承 Go2FieldCfg 野外地形基类，用于训练机器人自主跳跃过沟槽地形
包含地形、指令、终止条件、奖励函数、课程学习、PPO续训全套配置
"""
from os import path as osp
import numpy as np
# 导入Go2野外地形基础配置类
from legged_gym.envs.go2.go2_field_config import Go2FieldCfg, Go2FieldCfgPPO
# 配置字典合并工具，用于增量修改父类字典参数
from legged_gym.utils.helpers import merge_dict

class Go2JumpCfg(Go2FieldCfg):
    """Go2 跳跃沟壑任务环境总配置"""
    class init_state(Go2FieldCfg.init_state):
        pos = [0., 0., 0.4]  # 机器人初始世界坐标[x,y,z]，抬高初始高度适配跳跃场景

    class sensor(Go2FieldCfg.sensor):
        class proprioception(Go2FieldCfg.sensor.proprioception):
            # 本体传感器随机延迟区间 [最小值, 最大值]，单位秒，模拟真实传感器通信延迟
            latency_range = [0.04-0.0025, 0.04+0.0075]

    class terrain(Go2FieldCfg.terrain):
        max_init_terrain_level = 2  # 训练初始地形难度等级
        border_size = 5             # 整体地形外围空白边界宽度(m)
        slope_treshold = 20.        # 坡度判定阈值，大阈值允许更大倾斜沟壑
        curriculum = False          # 关闭地形难度自动递增，全程固定难度训练

        # 在父类障碍赛道配置基础上增量修改，生成跳跃沟槽地形
        BarrierTrack_kwargs = merge_dict(Go2FieldCfg.terrain.BarrierTrack_kwargs, dict(
            options=[
                "jump",  # 地形类型仅开启：跳跃沟槽
            ],
            # leap=dict(
            #     length=(0.3, 0.8),  # 沟槽前后长度随机范围(m)
            #     depth=(0.4, 0.8),   # 沟槽下陷深度随机范围(m)
            #     height=0.15,        # 沟槽两侧凸起边沿高度(m)
            # 跳跃障碍参数
            jump= dict(
                height= [0.05, 0.5],     # 高度范围
                depth= [0.1, 0.3],      # 深度范围
            ),
            wall_height=0.4,       # 墙体高度负值代表向下凹陷沟槽
            virtual_terrain=False,   # True=虚拟地形（显存占用低，穿透用数学计算）；False=真实物理高度场
            no_perlin_threshold=0.06,  # 柏林噪声过滤阈值，平滑沟槽边缘不规则起伏
        ))

        # 增量修改柏林噪声起伏地形参数
        TerrainPerlin_kwargs = merge_dict(Go2FieldCfg.terrain.TerrainPerlin_kwargs, dict(
            zScale=[0.05, 0.12],  # 地形起伏高度缩放上下限
        ))

    class commands(Go2FieldCfg.commands):
        # 关闭 goal_based 指令模式（Go2FieldCfg 默认开启），leap 训练使用简单速度指令
        # 与 go1_leap_config 行为一致
        is_goal_based = False

        class ranges(Go2FieldCfg.commands.ranges):
            lin_vel_x = [1.8, 1.5]   # 前进目标速度区间，固定向前冲刺跳跃
            lin_vel_y = [0.0, 0.0]   # 横向速度固定为0，只允许直行不左右偏移
            ang_vel_yaw = [0., 0.]   # 转向角速度固定为0，全程禁止转向

    class control(Go2FieldCfg.control):
        computer_clip_torque = True  # 开启仿真端扭矩裁剪，防止电机过载超限

    class termination(Go2FieldCfg.termination):
        # 回合提前终止判定条件列表，触发任意一条就重置环境
        termination_terms = [
            "roll",         # 机身翻滚角过大（侧翻）
            "pitch",        # 机身俯仰角过大（前栽/后仰翻车）
            "z_low",        # 机身高度过低，掉入沟槽卡死
            "z_high",       # 机身异常弹跳过高
            "out_of_track", # 机器人跑出沟槽赛道边界
        ]
        # 翻滚、俯仰阈值沿用父类 Go2FieldCfg 配置（roll=1.4, pitch=1.6）

        # 机身最低高度阈值配置，低于该高度判定卡死重置
        z_low_kwargs = dict(
            threshold=-0.1,
        )
        # 机身最高高度阈值配置，高于该高度判定异常弹跳重置
        z_high_kwargs = dict(
            threshold=2.0,
        )

    class domain_rand(Go2FieldCfg.domain_rand):
        class com_range(Go2FieldCfg.domain_rand.com_range):
            z = [-0.2, 0.2]  # 质心Z轴上下随机偏移范围，提升真机泛化

        # 环境重置时初始位置随机扰动
        init_base_pos_range = dict(
            x=[0.2, 0.8],
            y=[-0.25, 0.25],
        )
        # 环境重置时初始姿态微小倾斜扰动
        init_base_rot_range = dict(
            roll=[-0.1, 0.1],
            pitch=[-0.1, 0.1],
        )

        push_robots = False  # 关闭周期性外力推机器人，专注跳跃任务训练

    class rewards(Go2FieldCfg.rewards):
        """奖励函数权重配置：正向激励跳跃前进，多项惩罚约束姿态、功耗、碰撞、穿透"""
        class scales:
            # ---- 核心正向奖励 ----
            tracking_ang_vel = 0.05               # 小权重约束角速度稳定
            tracking_world_vel = 5.               # 主奖励：跟踪世界坐标系前进速度（与 go1_leap 一致）
                                                  # 用 world_vel 而非 lin_vel：跳跃俯仰时不会丢失前向奖励

            # ---- 能耗与平滑惩罚 ----
            energy_substeps = -7e-6               # 惩罚：四肢总功耗过大，节约能耗
            delta_torques = -1e-7                 # 惩罚：扭矩剧烈突变，动作抖动
            dof_acc = -1e-7                       # 惩罚：关节加速度过大，运动生硬
            torques = -4e-5                       # 惩罚：整体扭矩偏大，抑制暴力动作

            # # ---- 地形穿透惩罚（沟壑训练核心；需 LeggedRobotField env class） ----
            # penetrate_depth = -1e-2               # 惩罚：机体穿透地形深度过大（机身卡进沟槽内部）
            # penetrate_volume = -1e-4              # 惩罚：机体穿透总体积过大

            # ---- 安全约束惩罚 ----
            exceed_dof_pos_limits = -8e-1         # 惩罚：关节位置接近机械限位
            exceed_torque_limits_l1norm = -1.     # 惩罚：电机扭矩接近上限
            collision = -1.                       # 惩罚：大腿、小腿、机身意外碰撞地面

            # ---- 防绕行核心约束（需 LeggedRobotField env class） ----
            yaw_abs = -0.8                        # 惩罚：偏航角偏移（加大防转向绕开障碍）
            lin_pos_y = -0.8                      # 惩罚：横向偏移过大（加大防侧向绕行）
            orientation = -0.1                    # 惩罚：机身整体姿态倾斜过大
            hip_pos = -5.                         # 惩罚：髋关节偏离正常行走姿态

            # ---- 关节姿态约束 ----
            dof_error = -0.15                     # 惩罚：所有关节偏离参考姿态累积误差

        tracking_sigma = 0.35          # 速度跟踪高斯带宽，数值越大速度容错越高
        only_positive_rewards = False  # 允许负奖励，约束类惩罚可以正常生效
        soft_dof_pos_limit = 0.7      # 关节位置软限位比例，靠近限位提前施加惩罚

    class curriculum(Go2FieldCfg.curriculum):
        """穿透惩罚课程学习配置，超大阈值 = 禁用穿透难度自动升降"""
        penetrate_volume_threshold_harder = 900000
        penetrate_volume_threshold_easier = 1000000
        penetrate_depth_threshold_harder = 30000
        penetrate_depth_threshold_easier = 500000

# 自动拼接日志根目录路径
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

class Go2JumpCfgPPO(Go2FieldCfgPPO):
    """跳跃任务PPO算法训练配置，支持断点续训、自动命名实验、迭代调度"""
    class runner(Go2FieldCfgPPO.runner):
        experiment_name = 'jump_go2'              # 实验名称
        resume = True                             # 开启断点续训，从已有模型继续微调训练跳跃技能
        # 加载预训练的平地/粗糙地形行走模型路径
        load_run = osp.join(logs_root, "rough_go2",
            "Jun04_14-19-57_Go2Rough_pEnergy-2e-05_pDofErr-1e-02_pDofErrN-1e+00_pStand-2e+00_noResume",
        )

        # 自动拼接实验名称，编码关键超参数，方便区分不同版本实验结果
        run_name = "".join(["Skills_",
        ("Multi" if len(Go2JumpCfg.terrain.BarrierTrack_kwargs["options"]) > 1 else (Go2JumpCfg.terrain.BarrierTrack_kwargs["options"][0] if Go2JumpCfg.terrain.BarrierTrack_kwargs["options"] else "PlaneWalking")),
        ("_pEnergySubsteps" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.energy_substeps, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "energy_substeps", 0.0) != 0.0 else ""),
        ("_rTrackVel" + np.format_float_scientific(Go2JumpCfg.rewards.scales.tracking_world_vel, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "tracking_world_vel", 0.) != 0. else ""),
        ("_pTorqueExceed" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.exceed_torque_limits_l1norm, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "exceed_torque_limits_l1norm", 0.) != 0.0 else ""),
        ("_pPosY" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.lin_pos_y, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "lin_pos_y", 0.) != 0.0 else ""),
        ("_pTorques" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.torques, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "torques", 0.) != 0.0 else ""),
        ("_pHipPos" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.hip_pos, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "hip_pos", 0.) != 0.0 else ""),
        ("_pDorErr" + np.format_float_scientific(-Go2JumpCfg.rewards.scales.dof_error, precision=1, exp_digits=1) if getattr(Go2JumpCfg.rewards.scales, "dof_error", 0.) != 0.0 else ""),
        ("_noPenCurriculum" if Go2JumpCfg.curriculum.penetrate_volume_threshold_harder > 2e5 else ""),
        ("_noCurriculum" if not Go2JumpCfg.terrain.curriculum else ""),
        ("_noComputerClip" if not Go2JumpCfg.control.computer_clip_torque else ""),
        ("_noPush" if not Go2JumpCfg.domain_rand.push_robots else "_pushRobot"),
        ("_allowNegativeReward" if not Go2JumpCfg.rewards.only_positive_rewards else ""),
        ("_virtual" if Go2JumpCfg.terrain.BarrierTrack_kwargs["virtual_terrain"] else ""),
        ("_from" + "_".join(load_run.split("/")[-1].split("_")[:2]) if resume else "_noResume"),
        ])
        max_iterations = 20000  # 总训练迭代轮次
        save_interval = 200     # 每迭代200轮自动保存一次模型快照
