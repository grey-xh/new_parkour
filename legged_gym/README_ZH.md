机器人跑酷强化学习教程（中文翻译版）
本文为运动技能策略训练、跑酷策略蒸馏完整教程
环境安装

    创建 Python 虚拟环境或 Conda 环境，Python 版本支持 3.6、3.7、3.8（推荐 3.8）
    安装 Isaac Gym
        前往英伟达开发者官网下载安装 Isaac Gym Preview 4（旧版本未做兼容性测试）：https://developer.nvidia.com/isaac-gym
    bash
    运行

    cd isaacgym/python && pip install -e .

        运行示例程序验证安装是否正常
    bash
    运行

    cd examples && python 1080_balls_of_solitude.py

        遇到问题可查阅官方文档：isaacgym/docs/index.html
        本项目测试适配 PyTorch 版本：pytorch 2.4.1
    安装 rsl_rl（PPO 算法底层实现库）
        进入本项目仓库根目录执行：
    bash
    运行

    cd rsl_rl && pip install -e .

    安装 legged_gym 本体框架
    bash
    运行

    cd ../legged_gym && pip install -e .

使用说明
所有脚本必须在 legged_gym 项目根目录运行（该目录下存在 setup.py 文件）
Go2 四足机器人示例（新版、逻辑更简洁，不保证最终性能最优）
1. 训练平面行走基础策略
bash
运行

python legged_gym/scripts/train.py --headless --task go2

训练日志与模型默认保存路径：logs/rough_go2
2. 训练跑酷策略
本示例使用 ** 深度点云扫描（scandot）** 实现地形感知，因此移除匍匐（crawl）子技能

    打开配置文件 legged_gym/legged_gym/envs/go2/go2_field_config.py，将配置里 "{Your trained walking model directory}" 替换为上一步训练得到的行走策略文件夹名称
    启动跑酷训练：

bash
运行

python legged_gym/scripts/train.py --headless --task go2_field

训练日志与模型默认保存路径：logs/field_go2
3. 跑酷策略蒸馏

    修改配置文件 legged_gym/legged_gym/envs/go2/go2_distill_config.py 中三处占位内容：
        "{Your trained oracle parkour model folder}"：上一步训练得到的教师跑酷策略文件夹名
        "{The latest model filename in the directory}"：教师策略文件夹内最新的模型文件名
        "{A temporary directory to store collected trajectory}"：用于存放采集轨迹数据的临时文件夹
    标定深度相机外参，修改 sensor.forward_camera 类下的 position（位置）与 rotation（旋转）参数
    二选一执行蒸馏流程

    方案 1：单进程蒸馏（显卡性能强于 RTX 3090 可选）
    配置文件中将 multi_process_ 设置为 False，执行：
    bash
    运行

    python legged_gym/scripts/train.py --headless --task go2_distill

    方案 2：多 GPU 多进程蒸馏
        先启动训练主进程：
    bash
    运行

    python legged_gym/scripts/train.py --headless --task go2_distill

    进程会阻塞等待，并打印生成的日志文件夹名（示例：Jul18_07-22-08_Go2_10skills_fromJul16_07-38-08）
    2. 新开终端、使用另一张显卡启动数据采集进程，可并行启动多个采集进程加速：
    bash
    运行

    python legged_gym/scripts/collect.py --headless --task go2_distill --log --load_run {前面生成的日志文件夹名}

A1 四足机器人示例

    综合技能教师策略使用任务 a1_field，对应配置文件 a1_field_config.py 训练

bash
运行

python legged_gym/scripts/train.py --headless --task a1_field

    策略蒸馏使用任务 a1_distill，对应配置文件 a1_field_distill_config.py
    蒸馏默认采用多进程架构，最低硬件要求：至少 2 张显卡、每张显卡各运行一个进程，进程之间需要访问同一个共享文件夹

    先执行训练主进程：

bash
运行

python legged_gym/scripts/train.py --headless --task a1_distill

程序会提示你启动数据采集进程，并给出对应日志目录

    新开终端启动采集进程：

bash
运行

python legged_gym/scripts/collect.py --headless --task a1_distill --load_run {你的训练日志文件夹名}

采集进程加载策略并收集轨迹数据，数据会存入训练进程指定目录；蒸馏全部结束后可手动删除该临时数据文件夹
训练基础行走策略
启动命令：
bash
运行

python legged_gym/scripts/train.py --headless --task a1_field

日志输出路径：logs/a1_field，该文件夹名即为本次训练的 run 名称
单独训练各项专项技能

    启动不同任务分别训练攀爬、跳跃、匍匐、倾斜越障技能：任务名分别为 a1_climb、a1_leap、a1_crawl、a1_tilt，训练日志统一保存在 logs/a1_field
    默认采用虚拟地形软动力学约束训练；如需切换为真实地形硬动力学约束，修改对应配置文件中 virtural_terraion 字段为 False
        取消 class sensor 代码块注释，开启本体感知延迟仿真
        针对 a1_climb 攀爬任务切换硬约束时，务必修改配置内 climb["depth"] 深度参数
    务必修改对应配置文件内 load_run 字段，加载上一阶段预训练模型接续训练

跑酷策略完整蒸馏流程
硬件最低要求：至少两张支持 IsaacGym 渲染的显卡，单卡显存 ≥24GB（典型型号 RTX 3090）

    打开 a1_field_distill_config.py，修改 A1FieldDistillCfgPPO.algorithm.teacher_policy.sub_policy_paths，填入你自行训练的各项子技能策略日志路径
    运行数据采集生成数据集：

bash
运行

python legged_gym/scripts/collect.py --headless --task a1_distill

数据默认存放路径：logs/distill_{robot}_dagger

    可多次执行本命令生成多组数据集；可通过软链接将该文件夹挂载至高速文件系统，提升采集、训练速度

    修改配置：填写 A1FieldDistillCfgPPO.runner.pretrain_dataset.data_dir 为数据集路径列表，注释掉 A1FieldDistillCfgPPO.runner.pretrain_dataset.scan_dir
    启动第一轮蒸馏预训练：

bash
运行

python legged_gym/scripts/train.py --headless --task a1_distill

蒸馏日志输出路径：logs/distill_{robot}
5. 配置切换：注释 data_dir 字段，取消 scan_dir 字段注释
6. 修改 A1FieldDistillCfgPPO.runner.load_run，填入上一轮蒸馏日志文件夹名，接续训练
7. 启动 DAGGER 迭代优化：
bash
运行

python legged_gym/scripts/train.py --headless --task a1_distill

程序会阻塞并提示启动采集进程

    修改采集脚本 20~21 行，将 RunnerCls 改为 DaggerSaver
    新开终端执行采集命令：

bash
运行

python legged_gym/scripts/collect.py --headless --task a1_distill --load_run {训练进程提示的日志名称}

    可并行启动多个采集进程提速，详细参数参考采集脚本内部注释；只要 logs/distill_{robot}_dagger、logs/distill_{robot} 文件夹跨机共享，采集进程可部署在其他机器
    采集到一定数据后，在训练终端按下回车，训练进程自动加载新数据继续迭代训练

在仿真中可视化查看策略效果
通用格式：
bash
运行

python legged_gym/scripts/play.py --task {任务名} --load_run {run名称/模型日志路径}

{run_name} 可以填写包含 config.json 的日志文件夹绝对路径
示例命令

    查看 Go2 跑酷策略

bash
运行

python legged_gym/scripts/play.py --task go2_field --load_run /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/go2_field/Jun04_10-20-30_

    查看 Go2 基础行走策略

bash
运行

python legged_gym/scripts/play.py --task go2 --load_run /home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/rough_go2/Jun04_14-19-57_Go2Rough_pEnergy-2e-05_pDofErr-1e-02_pDofErrN-1e+00_pStand-2e+00_noResume

额外训练命令示例
bash
运行

python legged_gym/scripts/train.py --headless --task go2_leap

功能：无头模式训练 Go2 跳跃专项技能策略
