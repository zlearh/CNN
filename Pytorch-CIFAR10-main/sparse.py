import torch


def calculate_sparse_degree(pt_file_path):
    # 加载pt文件
    data = torch.load(pt_file_path)

    total_non_zero = 0  # 非零元素总数
    total_elements = 0  # 总元素数

    # 遍历pt文件中的所有张量
    if isinstance(data, dict):
        print(data)
        for key in data:
            tensor = data[key]
            input()
            if isinstance(tensor, torch.Tensor):
                total_non_zero += torch.count_nonzero(tensor).item()
                total_elements += tensor.numel()
    elif isinstance(data, torch.Tensor):
        total_non_zero += torch.count_nonzero(data).item()
        total_elements += data.numel()
    else:
        # 如果是其他类型，可能需要进一步处理
        print(f"数据类型为 {type(data)}，无法计算稀疏度。")
        return None

    # 计算稀疏度
    if total_elements == 0:
        print("总元素数为0，无法计算稀疏度。")
        return None

    sparsity = (total_elements - total_non_zero) / total_elements
    return sparsity


# 使用示例
pt_file_path = 'vgg_deploy_2_weights.pth'  # 替换为你的pt文件路径
sparsity = calculate_sparse_degree(pt_file_path)

if sparsity is not None:
    print(f"整个文件的稀疏度: {sparsity * 100:.2f}%")