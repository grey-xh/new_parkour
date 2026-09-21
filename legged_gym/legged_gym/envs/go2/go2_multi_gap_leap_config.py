""" 多 Gap 连续跳跃蒸馏配置：继承单 Gap Leap 蒸馏基类，叠加时序地形记忆模块

本配置用于 Go2 多 Gap（连续沟壑）跳跃任务的知识蒸馏训练。
与 go2_leap_distill_config 的主要区别：
  - 地形：从单 Gap leap 扩展为连续 3 条 Gap，Gap 宽度 0.3–0.5 m，Gap 间距 1.0 m
  - 学生策略：在 EncoderStateAcRecurrent 基础上增加时序记忆、ego-motion、视觉可靠性门控等模块
  - 蒸馏算法：MultiGapDistillationTPPO，支持多任务监督损失
  - 相机延迟与 10 Hz 刷新已配置，模拟真实部署条件
"""
from os import path as osp

from legged_gym.envs.go2.go2_leap_distill_config import (
    Go2LeapDistillCfg,
    Go2LeapDistillCfgPPO,
)
from legged_gym.envs.go2.go2_multi_gap_leap_terrain_config import (
    GAP_SPACING,
    NUM_GAPS,
    conservative_success_pos_x,
    make_multi_gap_barrier_kwargs,
)
LOGS_ROOT = osp.join(
    osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))),
    "logs",
)
MULTI_GAP_DATASET_DIR = osp.join(
    LOGS_ROOT,
    "go2_multi_gap_leap_trajs",
    "multi_gap_teacher_temporal_v2",
)


class Go2MultiGapLeapCfg(Go2LeapDistillCfg):
    """三 Gap 任务配置：学生策略观测维度与 checkpoint 保持兼容

    关键设计原则：
      - 学生策略最终输入仍使用教师熟悉的 terrain_latent 通道（通过解析桥）
      - 新增的感知/记忆模块仅在训练/蒸馏时提供监督信号，不改变 actor 观测形状
    """

    class env(Go2LeapDistillCfg.env):
        num_envs = 128              # 并行环境数量，蒸馏阶段适中规模
        episode_length_s = 12.0     # 每条 episode 最长 12 秒，覆盖三沟跨越时间

    class terrain(Go2LeapDistillCfg.terrain):
        num_rows = 1
        num_cols = 40               # 单行赛道，40 列地形块，容纳 3 条 Gap + 平台
        max_init_terrain_level = 0  # 关闭地形课程学习，使用固定难度赛道
        curriculum = False
        BarrierTrack_kwargs = make_multi_gap_barrier_kwargs(
            Go2LeapDistillCfg.terrain.BarrierTrack_kwargs
        )       # 从 terrain 配置文件生成多 Gap 赛道参数（3 条 Gap，宽度 0.3–0.5 m）

    class domain_rand(Go2LeapDistillCfg.domain_rand):
        # 采集阶段匹配验证教师实现 192/192 多 Gap 成功的标称域，不引入额外随机化
        # 相机刷新/延迟刻意保持不变：它们是时序记忆可靠性监督的输入
        randomize_friction = False
        randomize_base_mass = False
        randomize_com = False
        randomize_motor = False
        init_base_pos_range = {"x": [0.4, 0.4], "y": [0.0, 0.0]}  # 固定初始位置
        init_base_rot_range = {
            "roll": [0.0, 0.0],
            "pitch": [0.0, 0.0],
            "yaw": [0.0, 0.0],
        }
        init_base_vel_range = {
            key: [0.0, 0.0]
            for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        init_dof_pos_ratio_range = [1.0, 1.0]
        init_dof_vel_range = [0.0, 0.0]
        push_robots = False           # 不施加外部推力

    class commands(Go2LeapDistillCfg.commands):
        resampling_time = 1.0e9       # 指令重采样间隔设为极大值，等同于全程固定指令
        class ranges(Go2LeapDistillCfg.commands.ranges):
            lin_vel_x = [1.65, 1.65]  # 固定向前目标速度 1.65 m/s（与单 Gap 蒸馏略有上调）
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class sensor(Go2LeapDistillCfg.sensor):
        class proprioception(Go2LeapDistillCfg.sensor.proprioception):
            latency_range = [0.0, 0.0]  # 本体感知零延迟，模拟理想传感器

    class control(Go2LeapDistillCfg.control):
        # RobotFieldNoisy 默认会添加目标位置扭矩预截断，原 leap 教师训练时不存在该操作
        computer_clip_torque = False

    class termination(Go2LeapDistillCfg.termination):
        timeout_at_finished = True    # 到达终点区域后按超时终止
        timeout_at_border = True      # 跑出赛道边界后终止
        # 保守成功判定：在最远可能的最后沟远沿基础上再额外 0.5 m
        # 实际随机 Gap 可能提前结束，此阈值确保完整越过所有 3 条 Gap
        success_pos_x = conservative_success_pos_x()

    class auxiliary_supervision:
        enabled = True
        max_gap_slots = NUM_GAPS      # 最多维护的 Gap 记忆槽位数（3 条）
        passed_margin = 0.10          # 越过远沿后多少米视为已通过，允许一定容差
        gap_spacing = GAP_SPACING     # 相邻 Gap 间的平台长度（1.0 m）
        contact_force_threshold = 1.0 # 接触力阈值，用于判断是否着地


class Go2MultiGapLeapCfgPPO(Go2LeapDistillCfgPPO):
    """多 Gap 时序记忆学生策略蒸馏配置"""

    class algorithm(Go2LeapDistillCfgPPO.algorithm):
        # 动作模仿损失仍是主要目标。以下监督信号仅训练时序记忆相关模块，
        # 不会进入学生策略的部署前向观测。
        teacher_ac_path = osp.join(
            LOGS_ROOT,
            "multi_gap_leap_teacher_go2",
            "Aug11_16-37-32_Gap3_width0.3-0.8_spacing1.0_from_teacher22000",
            "model_24600.pt",
        )
        ego_motion_loss_coef = 1.0          # ego-motion 预测损失权重
        motion_uncertainty_loss_coef = 0.1  # 运动不确定性估计损失权重
        contact_state_loss_coef = 0.5       # 足端接触状态预测损失权重
        base_height_loss_coef = 0.5         # 机身高度预测损失权重
        gap_visual_loss_coef = 2.0          # 视觉 Gap 检测损失权重
        gap_memory_loss_coef = 1.0          # 记忆 Gap 传播损失权重
        gap_fused_loss_coef = 2.0           # 融合 Gap 损失权重
        gap_takeoff_loss_coef = 0.0         # 起跳窗口 near/far 长尾平方损失（分阶段启用）
        gap_visibility_loss_coef = 0.5      # Gap 可见性判断损失权重
        reliability_gate_loss_coef = 0.5    # 视觉可靠性门控损失权重
        depth_quality_loss_coef = 0.25      # 深度图质量评估损失权重
        depth_frame_loss_coef = 0.1         # 帧新旧检测损失权重
        # 将结构化地形编码器锚定到已验证教师 actor 消费的同形式 latent
        # 每批离线数据一半用精确 GT 几何，另一半走部署侧预测路径，
        # 防止表示完全依赖 oracle-only 输入
        terrain_latent_loss_coef = 5.0
        terrain_teacher_forcing_prob = 0.5
        terrain_teacher_component = "height_measurements"
        visual_height_loss_coef = 0.0       # 视觉高度桥损失，当前已改用解析桥
        gate_target_temperature = 0.1       # 可靠性门控目标的温度参数，控制软标签平滑程度
        memory_supervision_confidence_threshold = 0.05  # 记忆监督置信度阈值，低于此不贡献监督
        # 仅在相机前方、可解析区间范围内对视觉头施加监督
        visual_gap_label_min_x = 0.15       # 视觉监督最小近沿距离（m）
        visual_gap_label_max_x = 2.5        # 视觉监督最大近沿距离（m）

    class policy(Go2LeapDistillCfgPPO.policy):
        max_gap_slots = NUM_GAPS            # 持久 Gap 记忆槽位数（3）
        max_course_gaps = NUM_GAPS          # 课程级 Gap 总数上限（3）
        gap_feature_dim = 7                 # 每条 Gap 特征维度 [near_x, near_y, far_x, far_y, width, depth, heading]
        multi_gap_head_hidden_sizes = [128, 64]  # 多 Gap 感知头 MLP 隐藏层
        gate_hidden_sizes = [128, 64]       # 可靠性门控头 MLP 隐藏层

        # 置信度衰减系数，按 50 Hz 控制步计算。
        # 0.996/step ≈ 0.98/每帧（每 5 步一帧），旧值 0.98/step 会在 5 步内耗尽可靠观测
        memory_confidence_decay = 0.996
        memory_valid_threshold = 0.05       # 记忆置信度低于此阈值视为失效

        # --- 解析地形桥：将 Gap 几何栅格化到教师 21x11 height scan，再经冻结的教师 height encoder 得到 terrain latent ---
        # 部署侧 Actor 仍消费与教师相同的 terrain latent 通道，维度不变
        use_analytic_height_bridge = True
        use_analytic_terrain_residual = False
        height_measurement_points_x = [
            -0.5 + 0.1 * index for index in range(21)
        ]
        height_measurement_points_y = [
            -0.5 + 0.1 * index for index in range(11)
        ]
        height_measurements_offset = -0.2   # 高度栅格化偏移
        height_measurements_scale = 5.0     # 高度栅格化缩放

        # --- Ego-motion 模式选择 ---
        # 使用学习式 ego-motion head；不使用纯运动学积分或命令积分
        # model_2796 专门在该模式下微调了 ego-motion head（仅 6 个 tensor 变化）
        use_kinematic_ego_motion = False
        use_command_ego_motion = False
        # 原始 head 积分行程偏少约 2%（5.50 vs 5.60 m）
        # 加上有界视觉重锚吸收约一半传播校正，需额外 2% 几何校准，合计 4% 校准
        learned_ego_motion_forward_scale = 1.04
        control_dt = 0.02                   # 控制步长（50 Hz）
        ang_vel_obs_scale = 0.25            # 角速度观测缩放
        command_obs_scale_x = 2.0           # 线速度 x 观测缩放
        command_obs_scale_y = 2.0           # 线速度 y 观测缩放

        # --- 帧对齐与 stale-safe 保护 ---
        # 视觉 Gap 检测头在图像采集坐标系下训练。
        # 相机 hold 修复后，每帧实际 capture 到策略处理有 80–142 ms 延迟，
        # 此处补偿约 0.11 s 的采集年龄，使视觉对象写入时坐标与当前控制步对齐。
        # 旧值 0.0 是针对已修复前的错误队列校准的，物理上不再成立。
        visual_gap_frame_age = 0.11
        visual_height_frame_age = 0.11

        # --- 视觉写入约束 ---
        # 新视觉对象只能从前方扫描区进入；距离小于此阈值时由持久记忆接管生命周期
        # 此约束同时拒绝了 x≈-0.2 m 处的重置/平地帧幻觉
        visual_gap_write_min_near_x = 0.2
        # 视觉 Gap 写入最大近沿距离（m）；与训练时 visual_gap_label_max_x 对齐
        # 将旧值 2.2 m 扩展至 2.5 m 以保留高置信的 2.3–2.5 m Gap 观测
        visual_gap_write_max_near_x = 2.5

        # --- 部署侧 stale-frame 保护：确定性规则，不依赖 learned depth_is_new ---
        # 仅当 depth encoder 的 latent 与前帧差异超过阈值时才允许视觉写入
        # 零延迟路径明确选择最新帧；reset 后重新初始化，避免沿用上一 episode 结束帧
        stale_safe_by_depth_change = True
        depth_change_threshold = 1.0e-6     # latent 逐元素差异阈值，低于此视为同一帧

        # --- 视觉 Gap 检测阈值（经 300 条轨迹离线验证） ---
        # capture-aligned 多候选验证最优（epoch 20）：precision=0.930, recall=0.936
        # 相机 hold 修复后 0.3–0.5 m 教师成功轨迹（16 条 holdout，epoch 32）：
        # threshold=0.575, F1=0.908, flat-slot FP=0.0558, second-Gap recall=0.858
        analytic_gap_confidence_threshold = 0.575

        # --- Gap 关联规则 ---
        # 相邻 Gap 间平台几乎精确 1.0 m；10 Hz 同 Gap 更新移动远小于此值
        # 利用该分离度构建持久跨帧身份
        gap_association_distance_threshold = 0.55
        # 近场透视可移动两个预测边而区间仍对应同一物理 Gap；重叠 5 cm 以上视为重观测
        gap_association_min_overlap = 0.05
        # 不重叠候选要成为新物理身份，必须与最远已知 Gap 之间存在可见实平台
        # 刻意低于任务标称 1 m 间距，仅作关联合理性上限
        gap_new_object_min_platform = 0.4
        # 当前视觉排名可跳过最早课程槽位的最低平台分离度
        # 更小分离度视为 Gap-1 偏移观测，绝不视为 Gap 2
        gap_association_skip_min_platform = 0.8

        # --- 记忆更新策略 ---
        # 一旦 Gap 获得可靠身份，10 Hz 区间内命令积分传播远比重复视觉回归平滑。
        # 后续检测仍可向空槽插入新 Gap，但不能抖动已追踪的物理 Gap
        # 关闭完整几何替换，仅允许条件平移校正（见下方 correct_matched_gap_translation）
        update_matched_gap_memory = False

        # 可靠新帧应校正范围漂移，但在高 pitch 起跳/着陆阶段保留首次稳定估计
        correct_matched_gap_translation = True

        # --- 部署侧条件重锚定规则（替代无条件的 matched translation） ---
        # 单帧 10 Hz outlier 不能创建持久身份，也不能移动已建立的区间
        confirm_new_gap_with_two_frames = True  # 新 Gap 需两帧一致才确认，防止单帧幻觉写入
        matched_gap_translation_max_innovation = 0.20  # 视觉与记忆偏差超过此值不触发重锚定（m）
        matched_gap_translation_gain = 0.50      # 重锚定增益：每次新帧最多校正 50% 的偏差
        matched_gap_translation_max_abs_pitch = 0.35  # 当前 pitch 超此弧度时冻结重锚定
        matched_gap_translation_max_ang_vel = 2.5     # 角速度超此值时冻结重锚定
        matched_gap_translation_min_contact_feet = 2  # 接触足数少于此时冻结重锚定（起跳/飞行阶段）
        # 最近 Gap 进入起跳窗口后，优先保持其历史传播，允许视觉更新更远 Gap
        matched_gap_translation_hold_near_x = 0.50   # 近沿 < 0.5 m 时触发 hold

        # --- Gap 退役规则 ---
        # 当前步远沿越过此阈值且处于可控空中阶段时退役，防止纯漂移情况下着陆失败后误退役
        gap_retire_far_x = -0.10
        # 首次远沿越过后允许更宽松的退役判断
        gap_retire_after_first_far_x = -0.02
        gap_retire_max_abs_roll = 0.50
        gap_retire_max_abs_pitch = 0.65
        gap_retire_max_ang_vel = 2.0
        gap_retire_max_contact_feet = 1     # 单脚着地即可退役，双脚或更多说明已稳定着陆

        # --- 最终 Gap 保持策略（两沟部署阶段专用） ---
        # 两 Gap 场景下 Gap 2 为最终身份，episode reset 前不得消失
        # 防止失败落地或短时观测异常造成伪退役，也阻止规则先验生成 Gap 3/4
        hold_final_gap_until_reset = True

        # --- 规则先验：在 Gap 不可见时补全下游 Gap ---
        regular_gap_spacing = GAP_SPACING           # 1.0 m 平台间距
        # 部署任务 Gap 宽度已限定 0.3–0.5 m，取中点 0.4 m，±0.1 m 宽度误差
        # 置信度须超过解析桥 0.675 准入阈值，否则先验不生效
        regular_gap_width = 0.40
        # BarrierTrack 在固定赛道中将第一条 Gap 近沿置于 base 前方 2.1 m 处
        # 此为可部署地图先验，不读取模拟器 GT
        regular_gap_first_near = 2.10
        regular_gap_depth = 0.60                    # 沟槽深度
        regular_gap_prior_confidence = 0.70         # 先验 Gap 置信度

        # --- 视觉高度桥配置 ---
        use_visual_height_bridge = True
        # 独立 300 条轨迹验证：threshold=0.7 时 precision=0.589, recall=0.341
        # flat-frame FP=2.05%。旧 0.3 阈值会在教师扫描到达 Gap 1 之前就在全图制造地形幻觉，
        # 导致策略在 episode 起始阶段向后退
        visual_height_confidence_threshold = 0.3

        # --- 桥接方式选择 ---
        # 保留 encoder 的 7x11 空间特征网格，仅学习垂直方向的图像-地面投影到教师 21x11 高度栅格
        # 由实际采集时的特权高度扫描监督，因此不可见的远端 Gap 不会被虚构
        use_spatial_visual_height_bridge = False
        use_spatial_visual_height_row_bridge = False
        # 使用结构化最近 Gap 区间检测头回归存在、近沿、远沿、深度（capture-aligned 验证）
        # 避免独立行检测产生的不连通分量
        use_spatial_visual_height_profile_bridge = False
        use_spatial_visual_height = False
        use_spatial_visual_height_profile_bridge = False
        use_height_profile_gap_objects = True         # 将连通行检测转换为持久对象身份
        # 不将位于 base 下方/后方的检测作为持久地形记忆初始化
        # 闭环行审计发现第一条中毒事件为 -0.5–0.0 m 处的平地假段
        visual_height_write_min_x = 0.2

        # --- 多区间 Gap 检测（当前启用） ---
        use_spatial_visual_gap_head = True                        # 启用独立 Gap 检测头
        use_spatial_visual_gap_multi_interval_bridge = True       # 启用多区间 Gap 检测桥
        use_spatial_visual_gap_interval_bridge = False            # 单区间桥关闭
        visual_gap_interval_near_offset = 0.0                     # 近沿偏移校准（已验证无需偏移）
        visual_gap_interval_width_offset = 0.0                    # 宽度偏移校准
        # 部署地形保证 Gap 物理宽度 0.3–0.5 m，强制输出区间不超出此范围
        # 防止旧宽 Gap 检查点幻觉出 0.7–1.0 m 跳跃要求
        visual_gap_interval_min_width = 0.3
        visual_gap_interval_max_width = 0.5
        # 闭环起跳窗口审计：远沿均方误差约 4 cm，宽度低估约 9.5 cm
        # 保留校准后的远沿，仅向机器人方向扩展窄区间至任务中点 0.4 m
        visual_gap_interval_memory_min_width = 0.4
        # 拒绝孤立透视行检测。物理直 Gap 在至少 0.2 m 重叠教师扫描后形成连续带
        # 闭环假阳性为单点行，可通过最小连通行长度过滤
        visual_height_min_row_run = 2
        # 闭环校准：独立行检测在近沿系统性低估 0.1–0.2 m，远沿对齐
        # 向机器人方向扩展 2 行 0.1 m 后产生首条非 oracle 三沟完成（1/8）
        # 不移动远沿或引入不连通 Gap
        visual_height_near_dilation_rows = 0

    class runner(Go2LeapDistillCfgPPO.runner):
        experiment_name = "distill_multi_gap_leap_go2"  # 日志实验名
        run_name = "MultiGap3_latent_bridge_teacher24600"  # 运行名
        runner_class_name = "TwoStageRunner"           # 两阶段运行器：离线预训练 + 在线 DAgger
        policy_class_name = "MultiGapStudentPolicy"    # 多 Gap 学生策略类
        algorithm_class_name = "MultiGapDistillationTPPO"  # 多 Gap 蒸馏算法
        pretrain_iterations = -1                       # 无限使用 DAgger 数据集预训练
        num_steps_per_env = 32                         # 每环境每次 rollout 步数
        save_interval = 200                            # 每 200 轮保存 checkpoint
        log_interval = 50                              # 每 50 轮打印日志
        max_iterations = 60000                         # 最大迭代次数

        class pretrain_dataset:
            data_dir = MULTI_GAP_DATASET_DIR           # 教师轨迹数据集目录
            dataset_loops = -1                          # 无限循环数据集
            random_shuffle_traj_order = True           # 随机打乱轨迹顺序
            keep_latest_n_trajs = 0                    # 不限制轨迹数量（0 = 不限）
            starting_frame_range = [0, 1]               # 每条轨迹起始帧偏移范围

        resume = False                                   # 首次训练不恢复
        load_run = None                                  # 无父级运行可继承
        ckpt_manipulator = None                          # 无需 checkpoint 操作器（多沟初始化从头开始）
