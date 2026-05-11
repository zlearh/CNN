import torch
import torchvision.models as models
from models import *

# 假设你使用的是ResNet18模型，你需要先定义这个模型的类
device = torch.device('cuda')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms
import random
# 加载 .pth 文件中的 state_dict
state_dict = torch.load('./sample_model.pt')


# 定义一个处理卷积权重的函数
def process_conv_weights(weights,rand):
    if rand == 1:
        transform = transforms.Compose([
            # transforms.ToTensor(),  # 将张量转换为Tensor对象
            # transforms.RandomHorizontalFlip(),  # 随机水平翻转
            # transforms.RandomVerticalFlip(p=0.5),  # 随机垂直翻转
            # transforms.ColorJitter(brightness=0.1),  # 随机颜色抖动
            # transforms.RandomAffine(degrees=0,shear=(135, 135)),
            transforms.RandomAffine(degrees=0, translate=(0.3, 0.3))
            # transforms.RandomResizedCrop((3, 3), scale=(0.1, 0.2))
            # transforms.RandomRotation(90),  # 随机旋转（-10度到+10度之间）
        ])
    # elif  tensor_var == 2:
    # 	transform = transforms.Compose([
    # 		# transforms.ToTensor(),  # 将张量转换为Tensor对象
    # 		#transforms.RandomHorizontalFlip(),  # 随机水平翻转
    # 		#transforms.RandomVerticalFlip(p=0.5),  # 随机垂直翻转
    # 		#transforms.ColorJitter(brightness=0.1),  # 随机颜色抖动
    # 		# transforms.RandomAffine(degrees=0, translate=(0.3, 0.3)),
    # 		transforms.RandomResizedCrop((3, 3), scale=(0.8, 1.0))
    # 		#transforms.RandomRotation(90),  # 随机旋转（-10度到+10度之间）
    # 	])
    else:
        transform = transforms.Compose([
            # transforms.ToTensor(),  # 将张量转换为Tensor对象
            # transforms.RandomHorizontalFlip(),  # 随机水平翻转
            # transforms.RandomVerticalFlip(p=0.5),  # 随机垂直翻转
            # transforms.ColorJitter(brightness=0.1),  # 随机颜色抖动
            # transforms.RandomAffine(degrees=0, scale=(3,3.5)),
            transforms.RandomResizedCrop((weights.shape[-1], weights.shape[-1]), scale=(0.8, 1.0))
            # transforms.RandomRotation(90),  # 随机旋转（-10度到+10度之间）
        ])
    # 这里实现你想要的权重处理逻辑，例如归一化
    tra_weight = transform(weights)

    return tra_weight

def new_wei():
# 创建一个用于存储新权重的字典
    new_state_dict = {}

    for key, weights in state_dict.items():
        # 检查权重是否是卷积层的权重
        if key.endswith('.weight') and weights.ndimension() == 4  and weights.shape[-1] != 1:
            # 处理权重，确保它们是浮点数类型
            processed_weights = process_conv_weights(weights,random.choice([1,2]))

            # 更新 new_state_dict 中的权重
            new_state_dict[key] = nn.Parameter(processed_weights)
        else:
            # 如果权重不是四维的，或者不是卷积层的权重，直接复制原始权重
            # 确保它们是浮点数类型
            new_state_dict[key] = nn.Parameter(weights.float())

    # 保存处理后的权重到新的 .pth 文件
    torch.save(new_state_dict, 'processed_model_weights.pt')

def compare_weights(model1, model2):
    total_weights = 0
    different_weights = 0

    # 确保两个模型的参数数量和形状相同
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert p1.shape == p2.shape
        total_weights += torch.numel(p1)
        different_weights += torch.sum(torch.abs(p1 - p2)).item()

    return different_weights / total_weights * 100

def average_difference(model1_path, model2_path, num_comparisons=50):
    differences = []

    for _ in range(num_comparisons):
        # 加载模型权重
        new_wei()
        model1 = VGG_1d()
        model1.load_state_dict(torch.load(model1_path))
        model2 = VGG_1d()
        model2.load_state_dict(torch.load(model2_path))
        # 比较权重并计算差异百分比
        difference_percentage = compare_weights(model1, model2)
        print(difference_percentage)
        differences.append(difference_percentage)

    # 计算平均差异百分比
    average_difference_percentage = sum(differences) / num_comparisons
    return average_difference_percentage *100

average_diff_percentage = average_difference('sample_model.pt', 'processed_model_weights.pt')
print(f"The average difference over  comparisons is {average_diff_percentage:.2f}%")