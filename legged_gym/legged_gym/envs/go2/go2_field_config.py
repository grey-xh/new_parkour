
""" 训练完整跑酷专家策略的配置文件 """
import numpy as np
from os import path as osp
from collections import OrderedDict

# 导入基础配置：Go2机器人粗糙地形配置 + PPO算法配置
from legged_gym.envs.go2.go2_config import Go2RoughCfg, Go2RoughCfgPPO

# ===================== 环境主配置 =====================
class Go2FieldCfg( Go2RoughCfg ):
    # 机器人初始状态配置
    class init_state( Go2RoughCfg.init_state ):
        pos = [0.0, 0.0, 0.7]        # 机器人初始位置(x,y,z)，z轴高度0.7m
        zero_actions = False         # 不使用零动作初始化

    # 传感器配置
    class sensor( Go2RoughCfg.sensor):
        class proprioception( Go2RoughCfg.sensor.proprioception ):
            # 传感器延迟时间范围，单位：秒
            latency_range = [0.005, 0.045]

    # 地形生成配置（核心：障碍赛道跑酷地形）
    class terrain( Go2RoughCfg.terrain ):
        num_rows = 10                # 地形行数
        num_cols = 40                # 地形列数
        selected = "BarrierTrack"    # 选择地形类型：障碍赛道
        slope_treshold = 20.         # 坡度阈值（角度）

        max_init_terrain_level = 2   # 初始最大地形难度等级
        curriculum = True            # 开启课程学习（难度逐步提升）
        
        pad_unavailable_info = True  # 填充不可用信息
        # 障碍赛道详细参数
        BarrierTrack_kwargs = dict(
            # 赛道包含的障碍类型
            options= [
                "jump",              # 跳跃
                "leap",              # 跨越
                "hurdle",            # 跨栏
                "down",              # 下高台
                "tilted_ramp",       # 倾斜斜坡
                "stairsup",          # 上楼梯
                "stairsdown",        # 下楼梯
                "discrete_rect",      # 离散方块
                "slope",             # 斜坡
                "wave",              # 波浪地形
            ],
            # 跳跃障碍参数
            jump= dict(
                height= [0.05, 0.5],     # 高度范围
                depth= [0.1, 0.3],      # 深度范围
            ),
            # 跨越障碍参数
            leap= dict(
                length= [0.05, 0.8],     # 跨越长度
                depth= [0.5, 0.8],      # 深度
                height= 0.2,            # 预期跨越高度
            ),
            # 跨栏障碍参数
            hurdle= dict(
                height= [0.05, 0.5],     # 栏高
                depth= [0.2, 0.5],      # 栏深度
                curved_top_rate= 0.1,   # 弧形顶部概率
            ),
            # 下高台参数
            down= dict(
                height= [0.1, 0.6],     # 下落高度
                depth= [0.3, 0.5],     # 平台深度
            ),
            # 倾斜斜坡参数
            tilted_ramp= dict(
                tilt_angle= [0.2, 0.5],    # 倾斜角度
                switch_spacing= 0.,        # 切换间距
                spacing_curriculum= False, # 关闭间距课程学习
                overlap_size= 0.2,         # 重叠尺寸
                depth= [-0.1, 0.1],       # 深度范围
                length= [0.6, 1.2],       # 长度范围
            ),
            # 通用斜坡参数
            slope= dict(
                slope_angle= [0.2, 0.42],   # 坡度角度
                length= [1.2, 2.2],       # 斜坡长度
                use_mean_height_offset= True, # 使用平均高度偏移
                face_angle= [-3.14, 0, 1.57, -1.57], # 朝向角度
                no_perlin_rate= 0.2,      # 无噪声概率
                length_curriculum= True,  # 开启长度课程学习
            ),
            # 上斜坡参数
            slopeup= dict(
                slope_angle= [0.2, 0.42],
                length= [1.2, 2.2],
                use_mean_height_offset= True,
                face_angle= [-0.2, 0.2],
                no_perlin_rate= 0.2,
                length_curriculum= True,
            ),
            # 下斜坡参数
            slopedown= dict(
                slope_angle= [0.2, 0.42],
                length= [1.2, 2.2],
                use_mean_height_offset= True,
                face_angle= [-0.2, 0.2],
                no_perlin_rate= 0.2,
                length_curriculum= True,
            ),
            # 上楼梯参数
            stairsup= dict(
                height= [0.1, 0.3],        # 台阶高度
                length= [0.3, 0.5],       # 台阶长度
                residual_distance= 0.05,  # 剩余距离
                num_steps= [3, 19],       # 台阶数量范围
                num_steps_curriculum= True, # 台阶数课程学习
            ),
            # 下楼梯参数
            stairsdown= dict(
                height= [0.1, 0.3],
                length= [0.3, 0.5],
                num_steps= [3, 19],
                num_steps_curriculum= True,
            ),
            # 离散方块障碍参数
            discrete_rect= dict(
                max_height= [0.05, 0.2],  # 最大高度
                max_size= 0.6,            # 最大尺寸
                min_size= 0.2,            # 最小尺寸
                num_rects= 10,            # 方块数量
            ),
            # 波浪地形参数
            wave= dict(
                amplitude= [0.1, 0.15],   # 波浪振幅（米）
                frequency= [0.6, 1.0],    # 波浪频率（1/米）
            ),
            track_width= 3.2,             # 赛道宽度
            track_block_length= 2.4,      # 单个障碍块长度
            wall_thickness= (0.01, 0.6),  # 墙体厚度范围
            wall_height= [-0.5, 2.0],     # 墙体高度范围
            add_perlin_noise= True,       # 添加柏林噪声
            border_perlin_noise= True,    # 边界添加噪声
            border_height= 0.,            # 边界高度
            virtual_terrain= False,       # 关闭虚拟地形
            draw_virtual_terrain= True,   # 绘制虚拟地形
            engaging_next_threshold= 0.8, # 进入下一个障碍阈值
            engaging_finish_threshold= 0., # 完成赛道阈值
            curriculum_perlin= False,     # 关闭噪声课程学习
            no_perlin_threshold= 0.1,     # 无噪声阈值
            randomize_obstacle_order= True, # 随机障碍顺序
            n_obstacles_per_track= 1,     # 每个赛道障碍数量
        )

    # 机器人运动指令配置
    class commands( Go2RoughCfg.commands ):
        lin_cmd_cutoff = 0.2             # 线速度指令截断值
        class ranges( Go2RoughCfg.commands.ranges ):
            lin_vel_x = [-0.6, 2.0]      # x轴线速度范围（后退~前进）
        
        is_goal_based = True             # 开启基于目标点的指令模式
        class goal_based:
            x_ratio = None               # x轴比例（从线速度范围采样）
            y_ratio = 1.2                # y轴比例
            yaw_ratio = 1.               # 偏航角比例
            follow_cmd_cutoff = True     # 遵循指令截断
            x_stop_by_yaw_threshold = 1. # 偏航角超过阈值时停止x轴运动

    # 机器人模型资源配置
    class asset( Go2RoughCfg.asset ):
        terminate_after_contacts_on = [] # 接触后终止的部位（无）
        penalize_contacts_on = ["thigh", "calf", "base"] # 碰撞惩罚部位

    # 终止条件配置
    class termination( Go2RoughCfg.termination ):
        roll_kwargs = dict(
            threshold= 1.4,              # 翻滚角终止阈值（弧度）
        )
        pitch_kwargs = dict(
            threshold= 1.6,              # 俯仰角终止阈值（弧度）
        )
        timeout_at_border = True         # 到达边界超时终止
        timeout_at_finished = False      # 完成任务不超时

    # 奖励函数配置（核心：控制机器人学习的权重）
    class rewards( Go2RoughCfg.rewards ):
        class scales:
            tracking_lin_vel = 1.        # 线速度跟踪奖励权重
            tracking_ang_vel = 1.        # 角速度跟踪奖励权重
            energy_substeps = -2e-7      # 每步能量消耗惩罚
            torques = -1e-7              # 电机扭矩惩罚
            stand_still = -1.            # 静止惩罚
            dof_error_named = -1.        # 关节位置误差惩罚（命名关节）
            dof_error = -0.005           # 关节位置误差惩罚（通用）
            collision = -0.05            # 碰撞惩罚
            lazy_stop = -3.              # 懒惰停止惩罚
            exceed_dof_pos_limits = -0.1 # 超出关节位置限制惩罚
            exceed_torque_limits_l1norm = -0.1 # 超出扭矩限制惩罚
            penetrate_depth = -0.05      # 地形穿透深度惩罚

    # 观测噪声配置
    class noise( Go2RoughCfg.noise ):
        add_noise = False                # 关闭观测噪声

    # 课程学习参数
    class curriculum:
        penetrate_depth_threshold_harder = 100   # 高难度穿透阈值
        penetrate_depth_threshold_easier = 200  # 低难度穿透阈值
        no_moveup_when_fall = True              # 摔倒时不提升地形难度
    
# 日志根目录
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

# ===================== PPO算法训练配置 =====================
class Go2FieldCfgPPO( Go2RoughCfgPPO ):
    # 算法超参数
    class algorithm( Go2RoughCfgPPO.algorithm ):
        entropy_coef = 0.0              # 熵系数（0=关闭探索）

    # 训练运行器配置
    class runner( Go2RoughCfgPPO.runner ):
        experiment_name = "field_go2"   # 实验名称

        resume = True                   # 从已有模型继续训练
        # 加载预训练的平地/粗糙地形行走模型路径
        load_run = osp.join(logs_root, "rough_go2",
            "Jun04_14-19-57_Go2Rough_pEnergy-2e-05_pDofErr-1e-02_pDofErrN-1e+00_pStand-2e+00_noResume",
        )

        # 自动生成运行名称（包含关键超参数，方便区分实验）
        run_name = "".join(["Go2_",
            ("{:d}skills".format(len(Go2FieldCfg.terrain.BarrierTrack_kwargs["options"]))), # 障碍技能数量
            ("_pEnergy" + np.format_float_scientific(-Go2FieldCfg.rewards.scales.energy_substeps, precision=2)), # 能量惩罚
            ("_pTorques" + np.format_float_scientific(Go2FieldCfg.rewards.scales.torques, precision=2) if hasattr(Go2FieldCfg.rewards.scales, "torques") else ""), # 扭矩惩罚
            ("_pLazyStop" + np.format_float_scientific(Go2FieldCfg.rewards.scales.lazy_stop, precision=2) if hasattr(Go2FieldCfg.rewards.scales, "lazy_stop") else ""), # 懒惰惩罚
            ("_pPenD" + np.format_float_scientific(-Go2FieldCfg.rewards.scales.penetrate_depth, precision=2)), # 穿透惩罚
            ("_penEasier{:d}".format(Go2FieldCfg.curriculum.penetrate_depth_threshold_easier)), # 简易穿透阈值
            ("_penHarder{:d}".format(Go2FieldCfg.curriculum.penetrate_depth_threshold_harder)), # 困难穿透阈值
            ("_leapHeight" + np.format_float_scientific(Go2FieldCfg.terrain.BarrierTrack_kwargs["leap"]["height"], precision=2)), # 跨越高度
            ("_motorTorqueClip" if Go2FieldCfg.control.motor_clip_torque else ""), # 电机扭矩裁剪
            ("_noResume" if not resume else "_from" + "_".join(load_run.split("/")[-1].split("_")[:2])), # 加载预训练模型标识
        ])

        max_iterations = 38000          # 最大训练迭代次数
        save_interval = 10000           # 模型保存间隔
        log_interval = 100               # 日志打印间隔
