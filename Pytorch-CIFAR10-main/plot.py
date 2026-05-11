import re
import matplotlib.pyplot as plt

# 读取文本文件中的精度数据
def read_accuracy_data(filename):
    epochs = []
    accuracies = []
    with open(filename, 'r') as file:
        for line in file:
            # 使用正则表达式匹配精度数据
            match = re.search(r'Model accuracy on 10000 test images: (\d+\.\d+)%', line)
            if match:
                # 将精度转换为浮点数
                accuracy = float(match.group(1))
                # 提取epoch编号
                accuracies.append(accuracy)
    return  accuracies

# 绘制精度曲线
def plot_accuracy(accuracies,accuracies1):
    plt.figure(figsize=(10, 5))
    epochs = list(range(1, 101))

    plt.plot(epochs, accuracies[1::2], marker='o', label='train Accuracy')
    plt.plot(epochs, accuracies[0::2], marker='x', label='inference Accuracy')  # 绘制验证精度曲线
    plt.plot(epochs, accuracies1[1::2], marker='o', label='train Accuracy')
    plt.plot(epochs, accuracies1[0::2], marker='x', label='inference Accuracy')  # 绘制验证精度曲线
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('ResNet18')
    plt.legend()
    plt.grid(True)

    plt.show()

# 假设文本文件名为 'training_output.txt'
accuracies = read_accuracy_data('yuanlai18.txt')
accuracies1 = read_accuracy_data('ours.txt')

plot_accuracy(accuracies,accuracies1)