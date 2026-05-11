import torch
from torchinfo import summary
from models import *
from torch.nn import functional as F
model = VGG_2d()
# 加载模型
model.load_state_dict(torch.load('sample_model.pt'))

# 假设模型的输入是一个随机张量
input_size = (1, 3, 224, 224)  # 示例输入大小
x = torch.randn(input_size)

# 使用 torchinfo 计算 FLOPs
# 使用 torchinfo 计算 FLOPs
def calculate_flops(model, input_size):
    flops = summary(model, input_size=input_size, verbose=0).total_ops
    return flops

# 计算原始 FLOPs
original_flops = calculate_flops(model, input_size)
print(f"Original FLOPs: {original_flops / 1e9:.2f} G")

# 计算非零权重的 FLOPs
def calculate_non_zero_flops(model, input_size):
    non_zero_flops = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            weight = module.weight
            non_zero_ratio = (weight != 0).float().mean().item()
            flops = (
                weight.shape[0]
                * weight.shape[1]
                * weight.shape[2]
                * weight.shape[3]
                * input_size[2]
                * input_size[3]
                * non_zero_ratio
            )
            non_zero_flops += flops
        elif isinstance(module, torch.nn.Linear):
            weight = module.weight
            non_zero_ratio = (weight != 0).float().mean().item()
            flops = weight.shape[0] * weight.shape[1] * non_zero_ratio
            non_zero_flops += flops
    return non_zero_flops

non_zero_flops = calculate_non_zero_flops(model, input_size)
print(f"Non-zero FLOPs: {non_zero_flops / 1e9:.2f} G")