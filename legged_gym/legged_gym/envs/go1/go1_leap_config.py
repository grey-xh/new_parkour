"""
Go1LeapCfg：Unitree Go1 跨越沟壑跳跃专项训练配置
继承 Go1FieldCfg 野外地形基类，用于训练机器人自主跳跃过沟槽地形
包含地形、指令、终止条件、奖励函数、课程学习、PPO续训全套配置
"""
from os import path as osp
import numpy as np
# 导入Go1野外地形基础配置类
from legged_gym.envs.go1.go1_field_config import Go1FieldCfg, Go1FieldCfgPPO
# 配置字典合并工具，用于增量修改父类字典参数
from legged_gym.utils.helpers import merge_dict

class Go1LeapCfg(Go1FieldCfg):
    """Go1 跳跃沟壑任务环境总配置"""
    class init_state(Go1FieldCfg.init_state):
        pos = [0., 0., 0.4]  # 机器人初始世界坐标[x,y,z]，抬高初始高度适配跳跃场景

    #### 取消下面注释块即可启用真实物理地形，默认使用虚拟地形节省显存
    class sensor(Go1FieldCfg.sensor):
        class proprioception(Go1FieldCfg.sensor.proprioception):
            # 本体传感器随机延迟区间 [最小值, 最大值]，单位秒，模拟真实传感器通信延迟
            latency_range = [0.04-0.0025, 0.04+0.0075]
            # latency_range = [0.06-0.005, 0.06+0.005]  # 备选固定中心延迟方案
    #### 注释块结束

    class terrain(Go1FieldCfg.terrain):
        max_init_terrain_level = 2  # 训练初始地形难度等级
        border_size = 5             # 整体地形外围空白边界宽度(m)
        slope_treshold = 20.        # 坡度判定阈值，大阈值允许更大倾斜沟壑
        curriculum = False          # 关闭地形难度自动递增，全程固定难度训练

        # 在父类障碍赛道配置基础上增量修改，生成跳跃沟槽地形
        BarrierTrack_kwargs = merge_dict(Go1FieldCfg.terrain.BarrierTrack_kwargs, dict(
            options=[
                "leap",  # 地形类型仅开启：跳跃沟槽
            ],
            leap=dict(
                length=(0.3, 0.8),  # 沟槽前后长度随机范围(m)
                depth=(0.4, 0.8),   # 沟槽下陷深度随机范围(m)
                height=0.15,        # 沟槽两侧凸起边沿高度(m)
            ),
            wall_height=-0.4,       # 墙体高度负值代表向下凹陷沟槽
            virtual_terrain=True,   # ✅ True=虚拟地形（显存占用低，穿透用数学计算）；False=真实物理高度场地形
            no_perlin_threshold=0.06,  # 柏林噪声过滤阈值，平滑沟槽边缘不规则起伏
        ))

        # 增量修改柏林噪声起伏地形参数
        TerrainPerlin_kwargs = merge_dict(Go1FieldCfg.terrain.TerrainPerlin_kwargs, dict(
            zScale=[0.05, 0.12],  # 地形起伏高度缩放上下限
        ))

    class commands(Go1FieldCfg.commands):
        class ranges(Go1FieldCfg.commands.ranges):
            lin_vel_x = [1.8, 1.5]   # 前进目标速度区间，固定向前冲刺跳跃
            lin_vel_y = [0.0, 0.0]   # 横向速度固定为0，只允许直行不左右偏移
            ang_vel_yaw = [0., 0.]   # 转向角速度固定为0，全程禁止转向

    class control(Go1FieldCfg.control):
        computer_clip_torque = True  # 开启仿真端扭矩裁剪，防止电机过载超限

    class termination(Go1FieldCfg.termination):
        # 回合提前终止判定条件列表，触发任意一条就重置环境
        termination_terms = [
            "roll",         # 机身翻滚角过大（侧翻）
            "pitch",        # 机身俯仰角过大（前栽/后仰翻车）
            "z_low",        # 机身高度过低，掉入沟槽卡死
            "z_high",       # 机身异常弹跳过高
            "out_of_track", # 机器人跑出沟槽赛道边界
        ]
        # 翻滚、俯仰阈值沿用父类配置（已注释自定义修改代码）
        # roll_kwargs = merge_dict(Go1FieldCfg.termination.roll_kwargs, dict(
        #     threshold= 0.7,
        #     leap_threshold= 0.7,
        # ))
        # pitch_kwargs = merge_dict(Go1FieldCfg.termination.pitch_kwargs, dict(
        #     threshold= 0.7,
        #     leap_threshold= 0.7,
        # ))

        # 机身最低高度阈值配置，低于该高度判定卡死重置
        z_low_kwargs = merge_dict(Go1FieldCfg.termination.z_low_kwargs, dict(
            threshold=-0.1,
        ))
        # 机身最高高度阈值配置，高于该高度判定异常弹跳重置
        z_high_kwargs = merge_dict(Go1FieldCfg.termination.z_high_kwargs, dict(
            threshold=2.0,
        ))

    class domain_rand(Go1FieldCfg.domain_rand):
        class com_range(Go1FieldCfg.domain_rand.com_range):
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

    class rewards(Go1FieldCfg.rewards):
        """奖励函数权重配置：正向激励跳跃前进，多项惩罚约束姿态、功耗、碰撞、穿透"""
        class scales:
            tracking_ang_vel = 0.05               # 小权重约束角速度稳定
            tracking_world_vel = 5.               # 主奖励：跟踪世界坐标系前进速度，鼓励向前冲刺跳跃
            legs_energy_substeps = -7e-6          # 惩罚：四肢总功耗过大，节约能耗
            penetrate_depth = -1e-2               # 惩罚：机体穿透地形深度过大（机身卡进沟槽内部）
            penetrate_volume = -1e-4              # 惩罚：机体穿透总体积过大
            exceed_dof_pos_limits = -8e-1         # 惩罚：关节位置接近机械限位
            exceed_torque_limits_l1norm = -1.     # 惩罚：电机扭矩接近上限
            delta_torques = -1e-7                 # 惩罚：扭矩剧烈突变，动作抖动
            dof_acc = -1e-7                       # 惩罚：关节加速度过大，运动生硬
            torques = -4e-5                       # 惩罚：整体扭矩偏大，抑制暴力动作
            yaw_abs = -0.2                        # 惩罚：机身发生不必要偏转
            collision = -1.                       # 惩罚：小腿、大腿意外碰撞地面
            lin_pos_y = -0.4                      # 惩罚：横向偏移过大，跑出赛道中心线
            orientation = -0.1                    # 惩罚：机身整体姿态倾斜过大
            hip_pos = -5.                         # 惩罚：髋关节偏离正常行走姿态
            dof_error = -0.15                     # 惩罚：所有关节偏离参考姿态累积误差

        tracking_sigma = 0.35          # 速度跟踪高斯带宽，数值越大速度容错越高
        only_positive_rewards = False  # 允许负奖励，约束类惩罚可以正常生效
        soft_dof_pos_limit = 0.7      # 关节位置软限位比例，靠近限位提前施加惩罚

    class curriculum(Go1FieldCfg.curriculum):
        """穿透惩罚课程学习配置，超大阈值 = 禁用穿透难度自动升降"""
        penetrate_volume_threshold_harder = 900000
        penetrate_volume_threshold_easier = 1000000
        penetrate_depth_threshold_harder = 30000
        penetrate_depth_threshold_easier = 500000

# 自动拼接日志根目录路径
logs_root = osp.join(osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))), "logs")

class Go1LeapCfgPPO(Go1FieldCfgPPO):
    """跳跃任务PPO算法训练配置，支持断点续训、自动命名实验、迭代调度"""
    class runner(Go1FieldCfgPPO.runner):
        resume = True  # 开启断点续训，从已有模型继续微调训练跳跃技能
        # 多轮迭代续训历史路径，逐层迭代微调，最后一行是当前生效加载路径
        load_run = "{Your traind walking model directory}"
        # load_run = "Sep20_03-37-32_SkillopensourcePlaneWalking_pEnergySubsteps1e-5_pTorqueExceedIndicate1e-1_aScale0.5_tClip202025"
        # load_run = osp.join(logs_root, "field_a1_noTanh_oracle", "Sep27_14-56-25_Skills_leap_propDelay0.04-0.05_pEnergySubsteps-8e-06_pDofLimit8e-01_pCollision0.1_kp40_kd0.5fromSep27_02-44-48")
        load_run = osp.join(logs_root, "field_a1_noTanh_oracle", "Oct09_09-51-58_Skills_leap_propDelay0.04-0.05_pEnergySubsteps-8e-06_pPenD1.e-2_pDofLimit4e-01_pCollision0.5_kp40_kd0.5fromOct05_02-16-22")
        load_run = osp.join(logs_root, "field_go1_noTanh_oracle", "Oct25_11-39-12_Skills_leap_pEnertySubsteps4.e-5_pActRate2.e-1_pDofLimit8.e-1_pCollision5.e-1_noPropNoise_noTanh_zeroResetAction_actionCliphard_fromOct09_09-51-58")
        load_run = "Oct28_03-32-35_Skills_leap_pEnertySubsteps2.e-5_rTrackVel2._rAlive2.0_pActRate2.e-1_pHipPos5.e+0_noTanh_actionCliphard_virtual_fromOct25_11-39-12"
        load_run = osp.join(logs_root, "field_go1_noTanh_oracle", "Oct28_13-23-39_Skills_leap_pEnertySubsteps2.e-5_rTrackVel2._rAlive2.0_pSyncAllLegs6.e-1_pOrient6.e-1_pHipPos5.e+0_noTanh_actionCliphard_virtual_fromOct28_03-32-35")
        load_run = "Oct29_04-23-33_Skills_leap_pEnertySubsteps6.e-6_rTrackVel6._pTorqueExceed2.e-1_pPosY2.e-1_pTorques2.e-5_pHipPos5.e+0_pDorErrCond8.e-2_noComputerClip_noTanh_allowNegativeReward_actionCliphard_virtual_fromOct28_13-23-39"
        # load_run = "Oct29_08-30-23_Skills_leap_pEnertySubsteps6.e-6_rTrackVel6._pTorqueExceed2.e-1_pPosY2.e-1_pTorques2.e-5_pHipPos5.e+0_noComputerClip_noTanh_allowNegativeReward_actionCliphard_virtual_fromOct29_04-23-33"
        # load_run = "Oct29_15-46-30_Skills_leap_pEnertySubsteps6.e-6_rTrackVel6._pTorqueExceed2.e-1_pOrient3.e-1_pTorques2.e-5_noComputerClip_noTanh_allowNegativeReward_actionCliphard_virtual_fromOct29_08-30-23"
        load_run = "Oct30_02-07-26_Skills_leap_pEnertySubsteps6.e-6_rTrackVel6._pTorqueExceed1.e-1_pPosY4.e-1_pTorques2.e-5_pHipPos5.e+0_noPenCurriculum_noComputerClip_noTanh_allowNegativeReward_actionCliphard_virtual_fromOct29_04-23-33"
        load_run = "Oct30_04-10-12_Skills_leap_pEnertySubsteps4.e-6_rTrackVel5._pTorqueExceed3.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_noPenCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_02-07-26"
        load_run = "Oct30_05-07-24_Skills_leap_pEnertySubsteps5.e-6_rTrackVel5._pTorqueExceed4.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_noPenCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_04-10-12"

        load_run = "Oct30_05-08-03_Skills_leap_pEnertySubsteps6.e-6_rTrackVel5._pTorqueExceed4.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_noPenCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_04-10-12"
        load_run = "Oct30_05-08-20_Skills_leap_pEnertySubsteps6.e-6_rTrackVel5._pTorqueExceed5.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_noPenCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_04-10-12"
        load_run = "Oct30_07-32-10_Skills_leap_pEnertySubsteps6.e-6_rTrackVel5._pTorqueExceed8.e-1_pPosY4.e-1_pTorques4.e-5_pHipPos5.e+0_pDorErr1.5e-1_noPenCurriculum_noCurriculum_noComputerClip_noTanh_noPush_allowNegativeReward_actionCliphard_virtual_fromOct30_05-07-24"

        # 自动拼接实验名称，编码关键超参数，方便区分不同版本实验结果
        run_name = "".join(["Skills_",
        ("Multi" if len(Go1LeapCfg.terrain.BarrierTrack_kwargs["options"]) > 1 else (Go1LeapCfg.terrain.BarrierTrack_kwargs["options"][0] if Go1LeapCfg.terrain.BarrierTrack_kwargs["options"] else "PlaneWalking")),
        ("_pEnertySubsteps" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.legs_energy_substeps, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "legs_energy_substeps", 0.0) != 0.0 else ""),
        ("_rTrackVel" + np.format_float_positional(Go1LeapCfg.rewards.scales.tracking_world_vel) if getattr(Go1LeapCfg.rewards.scales, "tracking_world_vel", 0.) != 0. else ""),
        ("_rAlive{:.1f}".format(Go1LeapCfg.rewards.scales.alive) if getattr(Go1LeapCfg.rewards.scales, "alive", 0.) != 0. else ""),
        # ("_pActRate" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.action_rate, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "action_rate", 0.) != 0.0 else ""),
        # ("_pDofAcc" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.dof_acc, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "dof_acc", 0.) != 0.0 else ""),
        # ("_pDofLimit" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.exceed_dof_pos_limits, precision=1, exp_digits=1) if Go1LeapCfg.rewards.scales.exceed_dof_pos_limits != 0.0 else ""),
        # ("_pCollision" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.collision, precision=1, exp_digits=1) if Go1LeapCfg.rewards.scales.collision != 0.0 else ""),
        # ("_leapBonousCond" if getattr(Go1LeapCfg.rewards.scales, "leap_bonous_cond", 0.) != 0.0 else ""),
        ("_pTorqueExceed" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.exceed_torque_limits_l1norm, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "exceed_torque_limits_l1norm", 0.) != 0.0 else ""),
        # ("_pSyncAllLegs" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.sync_all_legs, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "sync_allLegs", 0.) != 0.0 else ""),
        # ("_pOrient" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.orientation, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "orientation", 0.) != 0.0 else ""),
        # ("_pPenD" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.penetrate_depth, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "penetrate_depth", 0.) != 0.0 else ""),
        ("_pPosY" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.lin_pos_y, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales.lin_pos_y", 0.) != 0.0 else ""),
        # ("_pPenV" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.penetrate_volume, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "penetrate_volume", 0.) != 0.0 else ""),
        ("_pTorques" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.torques, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "torques", 0.) != 0.0 else ""),
        ("_pHipPos" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.hip_pos, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "hip_pos", 0.) != 0.0 else ""),
        # ("_pDorErrCond" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.dof_error_cond, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "dof_error_cond", 0.) != 0.0 else ""),
        ("_pDorErr" + np.format_float_scientific(-Go1LeapCfg.rewards.scales.dof_error, precision=1, exp_digits=1) if getattr(Go1LeapCfg.rewards.scales, "dof_error", 0.) != 0.0 else ""),
        # ("_noPropNoise" if not Go1LeapCfg.noise.add_noise else ""),
        ("_noPenCurriculum" if Go1LeapCfg.curriculum.penetrate_volume_threshold_harder > 2e5 else ""),
        ("_noCurriculum" if not Go1LeapCfg.terrain.curriculum else ""),
        ("_noComputerClip" if not Go1LeapCfg.control.computer_clip_torque else ""),
        ("_noTanh"),
        ("_noPush" if not Go1LeapCfg.domain_rand.push_robots else "_pushRobot"),
        # ("_zeroResetAction" if Go1LeapCfg.init_state.zero_actions else ""),
        ("_allowNegativeReward" if not Go1LeapCfg.rewards.only_positive_rewards else ""),
        ("_actionClip" + Go1LeapCfg.normalization.clip_actions_method if getattr(Go1LeapCfg.normalization, "clip_actions_method", "") != "" else ""),
        ("_virtual" if Go1LeapCfg.terrain.BarrierTrack_kwargs["virtual_terrain"] else ""),
        ("_from" + "_".join(load_run.split("/")[-1].split("_")[:2]) if resume else ""),
        ])
        max_iterations = 20000  # 总训练迭代轮次
        save_interval = 200     # 每迭代200轮自动保存一次模型快照
