from os import path as osp
import numpy as np
from legged_gym.envs.go2.go2_field_config import Go2FieldCfg, Go2FieldCfgPPO
from legged_gym.utils.helpers import merge_dict

class Go2TiltCfg( Go2FieldCfg ):
    """
    为Go2机器人在倾斜地形上行走的训练配置文件。
    """

    # a note on virtual terrain:
    #   in virtual terrain, the terrain is not generated in open3d but through a height map produced by the terrain generator.
    #   this is faster and allows for curriculum learning.
    #   however, the robot's base/body is not aware of the virtual terrain and will not collide with it.
    #   the sensor's proprioception latency is a crucial factor for sim-to-real transfer.
    #   if you want to train on non-virtual terrain, uncomment the following sensor class.
    #### 如果要在“真实”地形（非虚拟）上训练，请取消注释以下内容 ####
    class sensor( Go2FieldCfg.sensor ):
        class proprioception( Go2FieldCfg.sensor.proprioception ):
            delay_action_obs = True # 模拟传感器延迟
            latency_range = [0.04-0.0025, 0.04+0.0075] # 延迟时间范围
    #### ---------------------------------------------------- ####
    
    class terrain( Go2FieldCfg.terrain ):
        """地形相关配置"""
        max_init_terrain_level = 2 # 初始地形的最大难度等级
        border_size = 5 # 地图边缘大小
        slope_treshold = 20. # 坡度阈值，超过此值的地形被认为是障碍
        curriculum = True # 是否启用课程学习，从易到难生成地形

        # 障碍物轨道配置
        BarrierTrack_kwargs = merge_dict(Go2FieldCfg.terrain.BarrierTrack_kwargs, dict(
            options= [
                "tilt", # 指定地形类型为倾斜地形
            ],
            tilt= dict(
                width= (0.24, 0.8), # 倾斜通道的宽度范围
                depth= (0.4, 1.), # 倾斜通道的长度范围（沿前进方向）
                opening_angle= 0.0, # [rad] 通道入口的开放角度，0表示直通道
                wall_height= 0.5, # 斜坡的高度
            ),
            virtual_terrain= False, # 是否使用虚拟地形。True速度快，但机器人身体不会与地形碰撞
            no_perlin_threshold= 0.06, # 不使用柏林噪声的阈值
        ))

        # 柏林噪声地形配置
        TerrainPerlin_kwargs = merge_dict(Go2FieldCfg.terrain.TerrainPerlin_kwargs, dict(
            zScale= [0.05, 0.1], # 地形在z轴上的缩放范围，即地形起伏程度
        ))

    class commands( Go2FieldCfg.commands ):
        is_goal_based = False
        """指令相关配置，即机器人的目标速度"""
        class ranges( Go2FieldCfg.commands.ranges ):
            lin_vel_x = [1.5, 1.8] # x方向（前进）线速度范围 (m/s)
            lin_vel_y = [0.0, 0.0] # y方向（侧向）线速度范围 (m/s)
            ang_vel_yaw = [0., 0.] # z轴角速度（转向）范围 (rad/s)

    class termination( Go2FieldCfg.termination ):
        """回合终止条件配置"""
        # 触发回合终止的额外条件
        termination_terms = [
            "roll", # 横滚角过大
            "pitch", # 俯仰角过大
            "z_low", # 身体高度过低
            "z_high", # 身体高度过高
            "out_of_track", # 偏离轨道
        ]
        # 横滚角终止条件的具体参数
        roll_kwargs = dict(
            threshold= 0.4, # 正常站立时的横滚角阈值 (rad)
            leap_threshold= 0.4, # 跳跃时的横滚角阈值 (rad)
        )
        # 高度过高终止条件的具体参数
        z_high_kwargs = dict(
            threshold= 2.0, # 身体高度阈值 (m)
        )
        z_low_kwargs = dict(threshold=0.2)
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

    class rewards( Go2FieldCfg.rewards ):
        """奖励函数配置"""
        class scales:
            # --- 正奖励 ---
            alive = 2. # 存活奖励，鼓励机器人持续运动

            # --- 负奖励（惩罚）---
            tracking_ang_vel = 0.05 # 跟踪角速度误差的奖励权重（通常为正，但如果误差大则效果为负）
            tracking_world_vel = 5.               # 主奖励：跟踪世界坐标系前进速度（与 go1_leap 一致）
            world_vel_l2norm = -1. # 世界坐标系下速度的L2范数，惩罚过大的速度
            energy_substeps = -1e-6 # 腿部能量消耗的惩罚
            
            # --- 碰撞惩罚 ---
            penetrate_depth = -4e-3 # 碰撞穿透深度的惩罚
            penetrate_volume = -4e-3 # 碰撞穿透体积的惩罚

            # --- 物理极限惩罚 ---
            exceed_dof_pos_limits = -1e-1 # 超出关节位置限制的惩罚
            exceed_torque_limits_i = -1e-1 # 超出关节力矩限制的惩罚
            collision = -1.                       # 惩罚：大腿、小腿、机身意外碰撞地面

            # ---- 防绕行核心约束（需 LeggedRobotField env class） ----
            yaw_abs = -0.8                        # 惩罚：偏航角偏移（加大防转向绕开障碍）
            lin_pos_y = -0.8                      # 惩罚：横向偏移过大（加大防侧向绕行）
        only_positive_rewards = False  # 允许负奖励，约束类惩罚可以正常生效
        soft_dof_pos_limit = 0.7      # 关节位置软限位比例，靠近限位提前施加惩罚

    class curriculum( Go2FieldCfg.curriculum ):
        """课程学习中调整难度的阈值"""
        penetrate_volume_threshold_harder = 9000 # 碰撞体积超过此值，增加难度
        penetrate_volume_threshold_easier = 10000 # 碰撞体积低于此值，降低难度
        penetrate_depth_threshold_harder = 300 # 碰撞深度超过此值，增加难度
        penetrate_depth_threshold_easier = 5000 # 碰撞深度低于此值，降低难度
# 自动拼接日志根目录路径
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")
class Go2TiltCfgPPO(Go2FieldCfgPPO):
    """跳跃任务PPO算法训练配置，支持断点续训、自动命名实验、迭代调度"""
    class runner(Go2FieldCfgPPO.runner):
        experiment_name = 'tilt_go2'              # 实验名称
        resume = True                             # 开启断点续训，从已有模型继续微调训练跳跃技能
        # 加载预训练的平地/粗糙地形行走模型路径
        load_run = osp.join(logs_root, "rough_go2",
            "Jun04_14-19-57_Go2Rough_pEnergy-2e-05_pDofErr-1e-02_pDofErrN-1e+00_pStand-2e+00_noResume",
        )
        
        # 自动生成本次运行的名称
        run_name = "".join(["Skill",
        ("Multi" if len(Go2TiltCfg.terrain.BarrierTrack_kwargs["options"]) > 1 else (Go2TiltCfg.terrain.BarrierTrack_kwargs["options"][0] if Go2TiltCfg.terrain.BarrierTrack_kwargs["options"] else "PlaneWalking")),
        ("_tiltMax{:.1f}".format(Go2TiltCfg.terrain.BarrierTrack_kwargs["tilt"]["width"][1]) if Go2TiltCfg.terrain.BarrierTrack_kwargs["tilt"]["width"][1] > 0.5 else ""),
        ])
        # resume = True # 是否从之前的检查点恢复训练
        # load_run = "rough_go2/Jun04_14-19-57_Go2Rough_pEnergy-2e-05_pDofErr-1e+00_pStand-2e+00_noResume" # 指定要加载的模型路径
        max_iterations = 30000 # 最大训练迭代次数
        save_interval = 200 # 模型保存间隔