import torch

ckpt_path = "/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/distill_leap_go2/Jul13_10-10-12_Go2_10skills_fromJun04_10-20-30/model_21000.pt"
loaded_dict = torch.load(ckpt_path, map_location="cpu")

# 取出模型权重
model_state = loaded_dict["model_state_dict"]

# 打印所有key，找到编码器第一层
for k in sorted(model_state.keys()):
    print(k, model_state[k].shape)

# 定位你报错的层：encoders.0.head.model.0.weight
print("\n===== Actor第一层输入维度 =====")
w = model_state["encoders.0.head.model.0.weight"]
print(f"权重shape: {w.shape}")
print(f"网络输入维度 in_features = {w.size(1)}")
# import torch

# ckpt_path = "/home/rx03118/IsaacGym_Preview_4_Package/parkour/legged_gym/logs/distill_leap_go2/Jul13_10-10-12_Go2_10skills_fromJun04_10-20-30/model_21000.pt"
# loaded_dict = torch.load(ckpt_path, map_location="cpu")
# model_state = loaded_dict["model_state_dict"]

# # 打印所有权重
# for k in sorted(model_state.keys()):
#     print(f"{k:40s} {model_state[k].shape}")

# # 读取视觉编码器第一层权重（当前正确key）
# print("\n=== 视觉编码器输入维度 ===")
# w = model_state["visual_encoder.head.model.0.weight"]
# print(f"权重shape: {w.shape}")
# print(f"策略观测总输入维度 in_features = {w.size(1)}")
