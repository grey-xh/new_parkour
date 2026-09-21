""" Go1 知识蒸馏配置文件：多专家教师（Mutex）→ 视觉学生策略

蒸馏流程：
  多个独立训练的教师子策略（walk/crawl/jump/leap/down）
  → ActorCriticClimbMutex 根据障碍类型自动路由
  → 打动作标签
  → 学生策略 VisualDeterministicRecurrent（仅依赖前向深度图 + 本体感知）

与 Go2 蒸馏的区别：
  - Go1 使用 ActorCriticClimbMutex（多专家架构），每个技能独立子策略，按障碍ID路由
  - Go2 使用 EncoderStateAcRecurrent（单一统一教师），一个模型处理所有地形
  - Go1 学生策略不含线速度估计器，Go2 有 Estimator 模块
  - Go1 域随机化更全面（噪声+重力偏置+摩擦等），sim2real 准备更充分

教师策略架构：
  ActorCriticClimbMutex
    ├── sub_policy[0]: walk  (ActorCriticRecurrent)
    ├── sub_policy[1]: crawl (ActorCriticRecurrent)
    ├── sub_policy[2]: jump  (ActorCriticRecurrent)
    ├── sub_policy[3]: leap  (ActorCriticRecurrent)
    └── sub_policy[4]: down  (ActorCriticRecurrent, jump-down分离)
"""
from collections import OrderedDict
import os
from datetime import datetime
import os.path as osp
import numpy as np
from legged_gym.envs.go1.go1_field_config import Go1FieldCfg, Go1FieldCfgPPO
from legged_gym.envs.a1.a1_field_distill_config import A1FieldDistillCfg, A1FieldDistillCfgPPO
from legged_gym.utils.helpers import merge_dict

# ===================== 环境配置（学生策略的观测和交互环境）=====================
class Go1FieldDistillCfg( Go1FieldCfg ):
    class env( Go1FieldCfg.env ):
        num_envs = 256  # 蒸馏阶段使用 256 个并行环境（训练教师时通常用 4096）

        # 学生观测组件：仅前向深度图 + 本体感知（48维）
        # Go1 的 proprioception 是一个整体 48 维向量，包含：
        #   lin_vel(3) + ang_vel(3) + projected_gravity(3) + commands(3)
        #   + dof_pos(12) + dof_vel(12) + last_actions(12)
        # 与 Go2 不同，Go2 将这些拆分为独立的有名组件
        obs_components = [
            "proprioception", # 48维 本体感知（整体向量）
            # "height_measurements", # 187维 高度扫描（注释掉，学生不使用）
            "forward_depth",  # 前向深度图
        ]

        # 特权观测组件：教师策略和 Critic 可访问
        privileged_obs_components = [
            "proprioception",   # 48维 本体感知
            # "height_measurements", # 注释掉
            # "forward_depth",       # 注释掉
            "base_pose",        # 6维  机身位姿 [x,y,z,roll,pitch,yaw]
            "robot_config",     # 1+3+1+12=17维  机器人配置（质心、质量、关节刚度等）
            "engaging_block",   # 1+(4+1)+2=8维  当前障碍信息（障碍ID one-hot + 进度 + 跳跃方向）
            "sidewall_distance",# 2维  机身到两侧墙壁距离
        ]
        use_lin_vel = False              # 学生观测中不含 lin_vel
        privileged_use_lin_vel = True     # 特权观测中含 lin_vel（通过 proprioception）
        # True 时特权观测不加噪声（用于跳跃训练的临时设置）
        privileged_obs_gets_privilege = False

    # 机器人初始位姿
    class init_state( Go1FieldCfg.init_state ):
        pos = [0.0, 0.0, 0.43]  # 初始基座高度 0.43m（Go1 机身更低）

    # ===================== 传感器配置 =====================
    class sensor( Go1FieldCfg.sensor ):
        # --- 前向深度相机（Intel RealSense D435i，USB 2.0）---
        class forward_camera( Go1FieldCfg.sensor.forward_camera ):
            resolution = [int(240/4), int(424/4)]  # 1/4 下采样 = [60, 106]
            ########## 相机外参：俯仰约30°（0.52 rad）下俯 ####################
            position = dict(
                mean= [0.245+0.027, 0.0075, 0.072+0.02],  # 相机在 base_link 位置 [x,y,z]
                std= [0.002, 0.002, 0.0002],               # 位置微小随机扰动
            )
            rotation = dict(
                lower= [0, 0.5, 0],   # pitch 下限 0.5 rad ≈ 28.6° 下俯
                upper= [0, 0.54, 0],  # pitch 上限 0.54 rad ≈ 30.9° 下俯
            )
            resized_resolution= [48, 64]               # 裁切后的最终分辨率
            output_resolution = [48, 64]               # 网络输入尺寸
            horizontal_fov = [85, 87]                  # 水平视场角范围 [度]（实测约 87°）
            # Go1 使用 USB 2.0 + D435i 相机，延迟较大
            latency_range = [0.25, 0.30]               # 视觉延迟 250~300ms（比 Go2 的 80~142ms 大很多）
            latency_resampling_time = 5.0               # 延迟重采样周期 [s]
            refresh_duration = 1/10                     # 10Hz 相机帧率（受限于 USB 2.0 带宽）

            # 立体 RGBD 相机模拟参数
            crop_top_bottom = [0, 0]                   # 不裁切上下
            crop_left_right = [int(60/4), int(46/4)]   # 左右各裁切 15/11 像素
            depth_range = [0.0, 2.0]                    # 深度值范围 [m]（2m，比 Go2 的 3m 近）

        # --- 本体感知延迟 ---
        class proprioception( Go1FieldCfg.sensor.proprioception ):
            delay_action_obs = False             # 不对动作观测添加延迟
            delay_privileged_action_obs = False  # 不对特权动作观测添加延迟

    # ===================== 障碍赛道地形配置 =====================
    class terrain( Go1FieldCfg.terrain ):
        num_rows = 2     # 2行地形（蒸馏阶段用小规模地形）
        num_cols = 1     # 1列
        max_init_terrain_level = 1
        curriculum = False  # 蒸馏阶段关闭课程学习

        selected = "BarrierTrack"  # 使用障碍赛道地形类型
        BarrierTrack_kwargs = dict(
            options= [
                # "tilt",  # 倾斜坡道（注释掉，本配置不使用）
                "crawl",   # 低矮匍匐通道
                "jump",    # 跳跃障碍（出现两次 = 2倍概率）
                "jump",
                "leap",    # 大跨度跨越
            ], # 每条赛道随机排列以上障碍类型
            n_obstacles_per_track= 4,       # 每条赛道 4 个障碍
            randomize_obstacle_order= True,  # 随机排列障碍顺序
            track_width= 1.6,                # 赛道宽度 [m]（Go1 窄赛道）
            track_block_length= 2.0,         # 单个障碍块沿 x 轴长度 [m]
            wall_thickness= (0.04, 0.3),     # 墙体厚度随机范围 [m]
            wall_height= (-0.5, 0.0),        # 墙体高度范围 [m]
            # --- 跳跃障碍参数 ---
            jump= dict(
                height= (0.40, 0.45),    # 跳跃高度 0.40~0.45m
                depth= (0.01, 0.01),     # 障碍纵深（沿前进方向）
                fake_offset= 0.03,        # 虚增偏移：视觉感知的障碍高度比物理高度高 3cm
                jump_down_prob= 0.5,      # 50% 概率为跳下（jump-down）
            ),
            # --- 匍匐通道参数 ---
            crawl= dict(
                height= (0.36, 0.5),     # 通道高度 0.36~0.5m（需压低机身通过）
                depth= (0.1, 0.2),       # 通道纵深
                wall_height= 0.6,        # 通道上方墙体高度
                fake_depth= 0.4,          # 虚增深度（视觉感知比实际深 0.4m）
            ),
            # --- 倾斜坡道参数（当前未使用）---
            tilt= dict(
                width= (0.34, 0.36),
                depth= (0.4, 0.6),
                opening_angle= 0.0,       # 入口开口角度 [rad]
                wall_height= 0.5,
            ),
            # --- 跨越障碍参数 ---
            leap= dict(
                length= (0.3, 0.74),     # 跨越距离 0.3~0.74m（适配真实环境）
                depth= (0.5, 0.6),       # 障碍物纵深
                height= 0.2,             # 预期跨越高度
                fake_offset= 0.1,         # 虚增偏移：视觉感知的间隙更大
                follow_jump_ratio= 0.5,   # 当跟随跳跃后出现时，不突然落到地面的比例
            ),
            add_perlin_noise= True,          # 地面添加柏林噪声起伏
            border_perlin_noise= True,       # 边界也添加噪声
            border_height= 0.,               # 边界高度
            virtual_terrain= False,          # 不使用虚拟地形
            draw_virtual_terrain= True,      # 但绘制虚拟地形标记
            engaging_next_threshold= 1.2,    # 前进超过此距离判定进入下一段障碍 [m]
            engaging_finish_threshold= 0.3,  # 距障碍结束此距离判定已完成 [m]
            check_skill_combinations= True,  # 检查技能组合合法性
            curriculum_perlin= False,        # 柏林噪声不随课程增加
            no_perlin_threshold= 0.04,       # 无柏林噪声概率阈值（适配真实环境）
            walk_in_skill_gap= True,         # 技能间隙允许步行过渡（适配真实环境）
        )

        # 柏林噪声参数
        TerrainPerlin_kwargs = dict(
            zScale= [0.01, 0.1],  # 地面高度起伏幅值 [m]（适配真实环境）
            frequency= 10,        # 噪声频率
        )

    # --- 运动指令（继承 A1 蒸馏配置：学生不响应速度指令）---
    class commands( A1FieldDistillCfg.commands ):
        pass  # 速度指令范围设为 [0,0]，学生跟随教师而非指令

    # --- 关节控制 ---
    class control( Go1FieldCfg.control ):
        computer_clip_torque = False  # 不启用软件端扭矩裁剪

    # --- 机器人 URDF 模型 ---
    class asset( Go1FieldCfg.asset ):
        terminate_after_contacts_on = ["base"]  # 机身(base)接触地面则终止 episode

    # --- 终止条件 ---
    class termination( A1FieldDistillCfg.termination ):
        out_of_track_kwargs = dict(
            threshold= 1.6,  # 偏离赛道中心超过 1.6m 判定出界 [m]
        )

    # ===================== 域随机化（sim2real 迁移关键）=====================
    class domain_rand( A1FieldDistillCfg.domain_rand ):
        randomize_com = True               # 随机化质心位置
        randomize_motor = True             # 随机化电机参数
        randomize_friction = True          # 随机化地面摩擦系数
        friction_range = [0.2, 2.0]        # 摩擦系数范围（0.2 极滑 ~ 2.0 高摩擦）
        randomize_base_mass = True         # 随机化机身质量
        push_robots = False                # 不随机推机器人
        init_dof_pos_ratio_range = [0.8, 1.2]  # 初始关节位置随机比例范围
        init_dof_vel_range = [-2., 2.]         # 初始关节速度随机范围 [rad/s]
        init_base_pos_range = dict(
            x= [0.4, 0.6],                 # 初始 x 位置随机偏移
            y= [-0.05, 0.05],              # 初始 y 位置随机偏移
        )
        randomize_gravity_bias = True           # 随机化重力方向偏置（关键域随机化）
        randomize_privileged_gravity_bias = False  # 特权观测中不加重力偏置噪声
        gravity_bias_range = dict(
            x= [-0.12, 0.12],              # x 方向重力偏置范围
            y= [-0.12, 0.12],              # y 方向重力偏置范围
            z= [-0.05, 0.05],              # z 方向重力偏置范围
        )

    # --- 奖励函数（蒸馏阶段不用，仅用于可视化）---
    class rewards( A1FieldDistillCfg.rewards ):
        class scales:
            pass  # 蒸馏阶段不依赖奖励函数

    # ===================== 观测噪声配置 =====================
    class noise( A1FieldDistillCfg.noise ):
        add_noise = True  # 开启本体感知噪声（模拟真实传感器）

        class noise_scales( A1FieldDistillCfg.noise.noise_scales ):
            # Go1 实测传感器噪声标准差
            ang_vel = 0.2          # 角速度噪声 std（实测约 0.02，此处放大了10倍）
            dof_pos = 0.0006       # 关节位置噪声 std（实测约 0.0002）
            dof_vel = 0.02         # 关节速度噪声 std（实测约 0.015）
            gravity = 0.06         # 重力方向噪声 std（实测约 0.05）

            # 以下观测不加噪声（由模型自身机制处理或置零）
            height_measurements = 0.0  # 高度扫描不加噪
            forward_depth = 0.0        # 深度图用立体噪声模拟
            base_pose = 0.0            # 机身位姿不加噪
            lin_vel = 0.0              # 线速度不加噪

        # 立体深度相机噪声模拟参数（模拟 D435i 的深度伪影）
        class forward_depth:
            stereo_min_distance = 0.12      # 立体匹配最小可靠距离 [m]（使用 240x424 分辨率）
            stereo_far_distance = 2.         # 远距离阈值 [m]
            stereo_far_noise_std = 0.08      # 远距离噪声标准差 [m]
            stereo_near_noise_std = 0.02     # 近距离噪声标准差 [m]
            stereo_full_block_artifacts_prob = 0.004   # 整块深度缺失概率（Go1 的 D435i 比 Go2 低）
            stereo_full_block_values = [0.0, 0.25, 0.5, 1., 3.]  # 缺失块填充值候选 [m]
            stereo_full_block_height_mean_std = [62, 1.5]         # 缺失块高度统计 [像素]
            stereo_full_block_width_mean_std = [3, 0.01]          # 缺失块宽度统计 [像素]
            stereo_half_block_spark_prob = 0.02                   # 半块噪点概率
            stereo_half_block_value = 3000                        # 半块噪点填充值（极大值）
            sky_artifacts_prob = 0.0001                           # 天空伪影概率
            sky_artifacts_far_distance = 2.                        # 超过此距离视为天空 [m]
            sky_artifacts_values = [0.6, 1., 1.2, 1.5, 1.8]      # 天空伪影填充值 [m]
            sky_artifacts_height_mean_std = [2, 3.2]              # 天空伪影高度统计
            sky_artifacts_width_mean_std = [2, 3.2]               # 天空伪影宽度统计

    # --- 仿真配置 ---
    class sim( Go1FieldCfg.sim ):
        no_camera = False  # 开启相机渲染（学生依赖深度图）

    # --- 课程学习（蒸馏阶段全部用默认值）---
    class curriculum:
        pass

# ===================== PPO 蒸馏训练配置 =====================
# 蒸馏目标函数：l1 = L1 范数（学生动作均值 vs 教师动作标签）
# 可选："real"(L2), "l1", "tanh"(BCE), "scaled_tanh", "max_log_prob"
distill_target_ = "l1"
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

class Go1FieldDistillCfgPPO( A1FieldDistillCfgPPO ):
    # ===================== 算法超参数 =====================
    class algorithm( A1FieldDistillCfgPPO.algorithm ):
        entropy_coef = 0.0               # 熵系数为 0：蒸馏阶段不探索
        value_loss_coef = 0.0            # 价值函数损失系数为 0：纯蒸馏，不优化 Critic
        num_learning_epochs = 1          # 1 epoch（微调模式；从头训练用 2）
        num_mini_batches = 2             # mini-batch 数量
        teacher_act_prob = "exp"         # 教师动作概率：指数衰减
                                          # "exp": prob = (1 - 1/2000)^iteration → 逐渐减少
        update_times_scale = 2000        # 教师动作概率指数衰减的 scale 参数
        using_ppo = False                # 关闭 PPO loss（纯蒸馏模式）
        distill_target = distill_target_ # "l1" 蒸馏损失
        buffer_dilation_ratio = 1.       # 缓冲区膨胀比例（1 = 不膨胀）
        learning_rate = 1.e-4            # 学习率 1e-4（比 Go2 的 3e-4 低，精细调整）
        optimizer_class_name = "AdamW"   # 优化器：AdamW

        # ===================== 教师策略：多专家 Mutex 架构 =====================
        teacher_policy_class_name = "ActorCriticClimbMutex"  # 多专家 + jump 上下分离
        teacher_ac_path = None  # Mutex 通过 sub_policy_paths 加载，不需要单一路径

        class teacher_policy (A1FieldDistillCfgPPO.policy ):
            # 教师观测维度：48 + 6 + 17 + 8 + 2 = 81 维
            num_actor_obs = 81  # 应等于 obs_segments 各段之和
            num_critic_obs = 81
            num_actions = 12    # 12 维动作（4腿 × 3关节）

            # 观测分段定义（用于 Mutex 提取 engaging_block 做障碍路由）
            obs_segments = OrderedDict(
                proprioception= (48,),                        # 本体感知 48维
                base_pose= (6,),                              # 机身位姿 6维
                robot_config= (1 + 3 + 1 + 12,),              # 机器人配置 17维
                engaging_block= (1 + (4 + 1) + 2,),           # 障碍信息 8维（Mutex 路由关键）
                sidewall_distance= (2,),                       # 侧墙距离 2维
            )
            env_action_scale = Go1FieldCfg.control.action_scale  # 动作缩放系数
            action_smoothing_buffer_len = 3  # 动作平滑缓冲区长度（Mutex 切换子策略时平滑过渡）
            reset_non_selected = "when_skill"  # 仅在技能切换时重置未被选中的子策略 RNN 状态

            # 子策略网络类型：基于 A1 体系的 ActorCriticRecurrent（GRU 循环网络）
            sub_policy_class_name = "ActorCriticRecurrent"

            # ==================== 子策略模型路径 ====================
            # 路径列表按障碍 ID 顺序排列：
            #   0: walk（行走） → 1: tilt（倾斜，未用） → 2: crawl（匍匐）
            #   3: jump（跳跃） → 4: leap（跨越）
            # 每组注释中保留的是不同版本训练的 checkpoint，方便回退和对比实验
            sub_policy_paths = [
                # --- 0: 行走策略 (walk) ---
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct27_20-22-36_WalkForward_pEnergySubsteps2e-5_rTrackVel3e+0_pYawAbs8e-1_pYPosAbs8e-01_pHipPos8e-01_noPropNoise_noTanh_actionCliphard_fromOct27_16-25-22"),
                # --- 1: 倾斜策略 (tilt) — 使用行走策略替代 ---
                os.path.join(logs_root, "field_a1_noTanh_oracle", "Oct11_12-24-22_Skills_tilt_propDelay0.04-0.05_pEnergySubsteps1e-5_pPenD2e-3_pDofLimit8e-1_rTilt8e-03_pCollision0.1_PushRobot_kp40_kd0.5_tiltMax0.40fromSep27_13-59-27"),
                # --- 2: 匍匐策略 (crawl) ---
                os.path.join(logs_root, "field_a1_noTanh_oracle", "Oct11_12-19-00_Skills_crawl_propDelay0.04-0.05_pEnergy-1e-5_pDof8e-01_pTorqueL14e-01_pPosY0.1_maxPushAng0.3_kp40_fromOct09_09-58-26"),
                # --- 3: 跳跃策略 (jump) ---
                # 历史版本记录（注释掉）：
                #   Oct13, Oct16 — A1 跳跃 0.10-0.45m
                #   Oct22, Oct24 — Go1 跳跃 0.4-0.5m（不同超参数）
                #   Oct25, Oct27, Oct28 — 持续调参优化
                #   Oct30 — 两个版本（不同惩罚权重）
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct28_11-05-56_Skills_jump_pEnergySubsteps2e-06_rTrackVel5._pYaw-1e-01_pHipPos5e+00_pCollision1e+00_propDelay0.04-0.05_noPropNoise_pushRobot_gamma0.999_noTanh_jumpRange0.4-0.5_allowNegativeReward_fromOct28_08-54-23"),
                # --- 4: 跨越策略 (leap) ---
                # 历史版本：Oct09(A1), Oct25(Go1), Oct28-v1, Oct28-v2
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct28_13-23-39_Skills_leap_pEnertySubsteps2.e-5_rTrackVel2._rAlive2.0_pSyncAllLegs6.e-1_pOrient6.e-1_pHipPos5.e+0_noTanh_actionCliphard_virtual_fromOct28_03-32-35"),
            ]

            # --- 跳下策略 (jump-down) ---
            # ActorCriticClimbMutex 把 jump 拆成 jump-up 和 jump-down 两个子策略
            # jump-down 策略被追加到 sub_policy_paths 末尾（索引 len-1）
            # 历史版本记录：
            #   Oct09(A1), Oct14(A1), Oct25(Go1), Oct26(Go1)
            jump_down_policy_path = os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct28_13-08-21_Skills_down_pEnergySubsteps-4e-05_rTrackVel5._pHipPos8e-01_rDownCond4.e-2_withPropNoise_noTanh_virtualfromOct28_07-38-39")

            # --- 各子策略的最优前向速度映射 ---
            # 每个子策略在自己擅长的速度下表现最好，Mutex 会覆盖指令速度
            cmd_vel_mapping = {
                0: 1.0,   # walk:  1.0 m/s
                1: 0.6,   # tilt:  0.6 m/s（慢速过倾斜坡道）
                2: 1.0,   # crawl: 1.0 m/s
                3: 1.0,   # jump:  1.0 m/s
                4: 1.5,   # leap:  1.5 m/s（快速助跑跨越）
            }

            # ==================== 无电脑裁剪 + 无电机裁剪版本的子策略路径 ====================
            # 这组 checkpoint 用于 computer_clip_torque=False 的场景
            # 包含了从 Go1/A1 混合训练的最终优选版本
            sub_policy_paths = [
                # 0: walk — 使用相同的行走策略
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct27_20-22-36_WalkForward_pEnergySubsteps2e-5_rTrackVel3e+0_pYawAbs8e-1_pYPosAbs8e-01_pHipPos8e-01_noPropNoise_noTanh_actionCliphard_fromOct27_16-25-22"),
                # 1: tilt — 使用行走策略替代
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct27_20-22-36_WalkForward_pEnergySubsteps2e-5_rTrackVel3e+0_pYawAbs8e-1_pYPosAbs8e-01_pHipPos8e-01_noPropNoise_noTanh_actionCliphard_fromOct27_16-25-22"),
                # 2: crawl — A1 匍匐策略
                os.path.join(logs_root, "field_a1_noTanh_oracle", "Oct11_12-19-00_Skills_crawl_propDelay0.04-0.05_pEnergy-1e-5_pDof8e-01_pTorqueL14e-01_pPosY0.1_maxPushAng0.3_kp40_fromOct09_09-58-26"),
                # 3: jump — Nov02 最终版（更高 spread 的后髋关节，entropy 0.01）
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Nov02_13-53-48_Skills_jump_pEnergySubsteps5e-05_rTrackVel5._pFHipPos5e+00_pTorqueExceed1.5e+00_propDelay0.04-0.05_noPropNoise_pushRobot_minStd0.21_entropy0.01_gamma0.999_noTanh_noComputerClip_jumpRange0.2-0.5_allowNegativeReward_fromOct30_13-00-12"),
                # 4: leap — Go1 跨越策略
                os.path.join(logs_root, "field_go1_noTanh_oracle", "Oct30_07-32-10_Skills_leap_pEnertySubsteps6.e-6_rTrackVel5._pTorqueExceed8.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_pDorErr1.5e-1_noPenCurriculum_noCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_05-07-24"),
            ]
            # 跳下策略
            jump_down_policy_path = os.path.join(logs_root, "field_go1_noTanh_oracle",
                "Oct30_03-42-56_Skills_down_pEnergySubsteps-1e-05_rTrackVel5._pTorqueL12e-01_pHipPos5e+00_rDownCond4.e-2_allowNegativeReward_pushRobot_noComputerClip_noPropNoise_noTanh_virtualfromOct29_22-07-51",
            )
            jump_down_vel = 1.0  # 跳下速度 1.0 m/s

            # 最终使用的速度映射（覆盖上方 cmd_vel_mapping）
            cmd_vel_mapping = {
                0: 1.0,   # walk
                1: 0.6,   # tilt
                2: 1.0,   # crawl
                3: 1.0,   # jump
                4: 1.5,   # leap
            }

    # ===================== 学生策略网络配置 =====================
    class policy( A1FieldDistillCfgPPO.policy ):
        # 学生策略继承 A1 蒸馏配置的视觉策略（VisualDeterministicRecurrent）
        # 视觉编码器：3 层 Conv2d → 128维全连接 → 128维潜在向量
        # 无 Estimator 模块（与 Go2 不同）
        pass

    # ===================== 训练运行器配置 =====================
    runner_class_name = "TwoStageRunner"  # 两阶段运行器：DAgger 预训练 + 在线蒸馏
    class runner( A1FieldDistillCfgPPO.runner ):
        experiment_name = "distill_go1"    # 实验名称
        num_steps_per_env = 32             # 每环境每次 rollout 步数

        # --- DAgger 预训练数据集配置 ---
        class pretrain_dataset:
            # scan_dir：自动扫描此目录，收集教师 rollout 的轨迹数据
            # 目录名编码了关键超参数（障碍类型、相机延迟、本体延迟、相机俯仰角、深度范围等）
            scan_dir = "".join([
                "/localdata_ssd/isaac_ziwenz_tmp/distill_go1_dagger/", datetime.now().strftime('%b%d_%H-%M-%S'), "_",
                "".join(Go1FieldDistillCfg.terrain.BarrierTrack_kwargs["options"]),
                "_vDelay{:.2f}-{:.2f}".format(
                    Go1FieldDistillCfg.sensor.forward_camera.latency_range[0],
                    Go1FieldDistillCfg.sensor.forward_camera.latency_range[1],
                ),
                "_pDelay{:.2f}-{:.2f}".format(
                    Go1FieldDistillCfg.sensor.proprioception.latency_range[0],
                    Go1FieldDistillCfg.sensor.proprioception.latency_range[1],
                ),
                ("_camPitch{:.2f}".format(
                    (Go1FieldDistillCfg.sensor.forward_camera.rotation["lower"][1] + Go1FieldDistillCfg.sensor.forward_camera.rotation["upper"][1]) / 2
                )),
                ("_depthMax{:.1f}".format(Go1FieldDistillCfg.sensor.forward_camera.depth_range[1])),
                ("_jumpOffset{:.2f}".format(Go1FieldDistillCfg.terrain.BarrierTrack_kwargs["jump"]["fake_offset"])),
                ("_noComputerClip" if not Go1FieldDistillCfg.control.computer_clip_torque else ""),
                ("_randOrder" if Go1FieldDistillCfg.terrain.BarrierTrack_kwargs["options"] else ""),
            ])
            dataset_loops = -1               # 无限循环数据集
            random_shuffle_traj_order = True  # 随机打乱轨迹顺序
            keep_latest_ratio = 1.0           # 保留最新轨迹的比例
            keep_latest_n_trajs = 3000        # 最多保留 3000 条轨迹
            starting_frame_range = [0, 100]   # 每条轨迹起始帧随机偏移范围

        # --- 断点续训 ---
        resume = True
        # 加载路径：按时间顺序记录了多次训练迭代
        # 每次在之前 checkpoint 基础上继续训练，不断优化
        load_run = "Oct20_05-35-58_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_jumpA1Oct19_06-29-14_noTanh_fromOct08_14-51-22"
        load_run = "Oct21_09-01-45_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_jumpA1Oct16_10-55-09_noTanh_fromOct20_05-35-58"
        load_run = "Oct21_16-21-33_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_depthMax2.0_jumpA1Oct16_10-55-09_noTanh_fromOct21_09-01-45"
        load_run = "Oct22_02-25-42_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_depthMax2.0_jumpA1Oct16_10-55-09_noTanh_fromOct21_16-21-33"
        load_run = "Oct24_15-43-34_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_depthMax2.0_zeroResetAction_actionCliphard_jumpOct24_07-41-26_noTanh_fromOct22_02-25-42"
        load_run = "Oct25_17-10-09_distill_crawljumpjumpleap_withDown_vDelay0.25-0.30_camPitch0.52_depthMax2.0_actionCliphard_jumpOct25_11-36-16_downOct25_11-36-31_noTanh_fromOct24_15-43-34"
        # 以下两个版本使用了错误的 walk 和 jump 子策略（注释掉）
        # load_run = "Oct26_15-38-28_..."
        # load_run = "Oct27_06-00-07_..."
        load_run = "Oct28_16-16-58_distill_crawljumpjumpleap_vDelay0.25-0.30_camPitch0.52_depthMax2.0_addPropNoise_gravityBias_actionCliphard_jumpOct28_11-05-56_fricMax2.0_noTanh_fromOct25_17-10-09"
        # 当前最终使用的 checkpoint：修复了 jump 和 leap 策略
        load_run = "Oct30_16-31-09_distill_crawljumpjumpleap_vDelay0.25-0.30_camPitch0.52_depthMax2.0_addPropNoise_gravityBias_actionCliphard_noComputerClip_oracleResetWhenSkill_fricMax2.0_noTanh_fromOct28_16-16-58"

        # --- 训练参数 ---
        max_iterations = 100000  # 最大迭代次数（比 Go2 的 60000 更多）
        save_interval = 2000     # 每 2000 轮保存一次模型
        log_interval = 100       # 每 100 轮打印日志

        # --- 自动生成运行名称 ---
        # 编码关键超参数：障碍类型、相机延迟、相机俯仰角、深度范围、跳跃偏移、摩擦范围等
        run_name = "".join(["distill_",
            "".join(Go1FieldDistillCfg.terrain.BarrierTrack_kwargs["options"]),
            "_vDelay{:.2f}-{:.2f}".format(
                Go1FieldDistillCfg.sensor.forward_camera.latency_range[0],
                Go1FieldDistillCfg.sensor.forward_camera.latency_range[1],
            ),
            ("_camPitch{:.2f}".format(
                (Go1FieldDistillCfg.sensor.forward_camera.rotation["lower"][1] + Go1FieldDistillCfg.sensor.forward_camera.rotation["upper"][1]) / 2
            )),
            ("_depthMax{:.1f}".format(Go1FieldDistillCfg.sensor.forward_camera.depth_range[1])),
            ("_jumpNov02_13-53-48"),     # 使用的跳跃策略版本标识
            ("_leapVel1.5"),             # 跨越速度 1.5m/s
            ("_jumpOffset{:.2f}".format(Go1FieldDistillCfg.terrain.BarrierTrack_kwargs["jump"]["fake_offset"])),
            ("_oracleResetWhenSkill"),   # Oracle 在技能切换时重置
            ("_fricMax{:.1f}".format(Go1FieldDistillCfg.domain_rand.friction_range[1])),
            ("_noTanh"),                 # 不使用 tanh 激活
            ("_from" + "_".join(load_run.split("/")[-1].split("_")[:2]) if resume else "_noResume"),
        ])

        # ==================== 实验变体记录 ====================
        # 以下是 2023年10月~11月 期间的实验迭代历史，记录了不同超参数组合的尝试：
        """
        1. Faster leap (1.5m/s)
            higher offset 0.1 for jump up
        2. Longer leap offset 0.2, faster leap (1.5m/s)
            higher offset 0.1 for jump up
        3. Faster leap (1.5m/s)
            higher offset 0.1 for jump up
            from older ckpt
        4. Faster leap (1.5m/s)
            faster jump (1.2m/s) and higher offset 0.1 for jump up
            from older ckpt
            smaller learning rate 1e-4
        ---- 20231101 after testing previous ckpts ----
        5. Faster leap (1.5m/s)
            normal 0.05 offset for jump up, normal (1.0m/s) jump
            from older ckpt (Oct28_16-16-58)
            same learning rate as Oct30_16-31-09
        6. Faster leap (1.5m/s)
            slight higher 0.07 offset for jump up, faster (1.2m/s) jump
            from older ckpt (Oct28_16-16-58)
            lower learning rate as 1e-4
        ---- 20231102 after testing previous ckpts ----
        New jump oracle to test:
            * Nov02_11-07-49_Skills_jump_... (pTorqueExceed1.8e+00)
              Nov02_11-09-03_Skills_jump_... (pTorqueExceed2e+00)
              Nov02_13-53-13_Skills_jump_... (minStd0.22, entropy0.01)
            * Nov02_13-53-48_Skills_jump_... (minStd0.21, entropy0.01)  ← 最终选用
        7. Faster leap (1.5m/s)
            lower 0.05 offset for jump up, normal (1.0m/s) jump
            using new jump oracle
            same older ckpt (Oct28_16-16-58)
            same learning rate as Oct30_16-31-09 (1.5e-4)
        8. Faster leap (1.5m/s)
            lower 0.03 offset for jump up, normal (1.0m/s) jump
            using new jump oracle
            new ckpt (Oct30_16-31-09)
            lower learning rate as 1e-4
        """
