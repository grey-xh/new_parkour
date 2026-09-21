
 
 教师轨迹采集
 python legged_gym/legged_gym/scripts/1_collect.py   --task go2_leap_distill_v1   --checkpoint_path /workspace/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap/model_22000.pt   --headless   --num_envs 2048   --target_trajectories 2000   --max_attempts 4000  --seed 42 --output_dir /workspace/parkour/legged_gym/logs/go2_leap_distill_trajs/teacher_model_22000_playmatched_noclip_fresh_v1

 教师轨迹蒸馏学生训练
python legged_gym/legged_gym/scripts/train.py   --task go2_leap_distill_v1   --headless   --offline_dataset_only   --num_envs 512   --resume   --load_run /workspace/parkour/legged_gym/logs/leap_go2/Jul03_17-07-06_Go2Leap  --checkpoint 22000   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_distill_trajs/teacher_model_22000_playmatched_noclip_fresh_v1   --keep_latest_n_trajs 0   --start_at_trajectory_beginning   --max_iterations 1200   --run_name leap_bc_from_teacher22000   --num_mini_batches 2   --num_learning_epochs 2   --learning_rate 1e-4


学生策略评估
 python legged_gym/legged_gym/scripts/1_play.py   --task go2_leap_distill_v1   --headless   --num_envs 32   --checkpoint_path /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_11-27-46_leap_bc_from_teacher22000/model_23200.pt   --episodes 120   --episode_length 8   --command_velocity 1.65   --seed 21   --no_plots   --output_dir legged_gym/logs/distill_leap_go2/Aug06_09-35-35_leap_bc_from_teacher22000/eval_model_1200_seed21

out：sucess rate 16%

 学生策略轨迹采集
  python legged_gym/legged_gym/scripts/collect.py   --task go2_leap_distill_v1   --headless   --num_envs 1024   --load_run /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_11-27-46_leap_bc_from_teacher22000   --teacher_prob 0.0   --action_std 0.0   --disable_perlin   --target_trajectories 2000   --seed 31   --output_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger01_from_model23200_seed31

  教师学生轨迹蒸馏学生训练
 python legged_gym/legged_gym/scripts/train.py   --task go2_leap_distill_v1   --headless   --offline_dataset_only   --num_envs 512   --resume   --load_run /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_11-27-46_leap_bc_from_teacher22000   --checkpoint 23200   --disable_ckpt_manipulator   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_distill_trajs/teacher_model_22000_playmatched_noclip_fresh_v1   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger01_from_model23200_seed31   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger01_from_model23200_seed31   --keep_latest_n_trajs 0   --start_at_trajectory_beginning   --max_iterations 1200   --run_name leap_dagger01_from23200   --distill_target mse_sum   --num_mini_batches 2   --num_learning_epochs 2   --learning_rate 1e-4


学生策略评估
python legged_gym/legged_gym/scripts/1_play.py   --task go2_leap_distill_v1   --headless   --num_envs 32   --checkpoint_path /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_17-38-46_leap_dagger01_from23200/model_24400.pt   --episodes 120   --episode_length 8   --command_velocity 1.65   --seed 21   --no_plots   --output_dir legged_gym/logs/distill_leap_go2/Aug06_20-35-35_leap_bc_from_teacher24400/eval_model_2000_seed21


<!-- python legged_gym/legged_gym/scripts/1_play.py   --task go2_multi_gap_leap   --headless   --num_envs 32   --checkpoint_path /workspace/parkour/legged_gym/logs/distill_multi_gap_leap_go2/Aug12_10-09-11_MultiGap3_teacher22000_temporal/model_9200.pt   --episodes 120   --episode_length 8   --command_velocity 1.65   --seed 21   --no_plots   --output_dir legged_gym/logs/distill_multi_gap_leap_go2/Aug06_20-35-35_leap_bc_from_teacher24400/eval_model_2000_seed21 -->

 out：sucess rate 55%

学生轨迹再采集
python legged_gym/legged_gym/scripts/collect.py   --task go2_leap_distill_v1   --headless   --num_envs 1024   --load_run /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_17-38-46_leap_dagger01_from23200   --teacher_prob 0.0   --action_std 0.0   --disable_perlin   --target_trajectories 2000   --seed 31   --output_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger02_from_model24400_seed31


再蒸馏
 python legged_gym/legged_gym/scripts/train.py   --task go2_leap_distill_v1   --headless   --offline_dataset_only   --num_envs 512   --resume   --load_run /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug06_17-38-46_leap_dagger01_from24400   --checkpoint 24400   --disable_ckpt_manipulator   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_distill_trajs/teacher_model_22000_playmatched_noclip_fresh_v1   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger01_from_model23200_seed31   --dataset_dir /workspace/parkour/legged_gym/logs/go2_leap_dagger_trajs/dagger02_from_model24400_seed31   --keep_latest_n_trajs 0   --start_at_trajectory_beginning   --max_iterations 1200   --run_name leap_dagger02_from24400   --distill_target mse_sum   --num_mini_batches 2   --num_learning_epochs 2   --learning_rate 1e-4



学生策略评估
python legged_gym/legged_gym/scripts/1_play.py   --task go2_leap_distill_v1   --headless   --num_envs 32   --checkpoint_path /workspace/parkour/legged_gym/logs/distill_leap_go2_v1/Aug07_10-01-53_leap_dagger02_from24400/model_25600.pt   --episodes 120   --episode_length 8   --command_velocity 1.65   --seed 21   --no_plots   --output_dir legged_gym/logs/distill_leap_go2_v1/Aug07_10-01-53_leap_dagger02_from24400/eval_model_2000_seed21
 
 