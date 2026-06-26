import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
import os

# 1. 定义极简 CNN 网络
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, bias=True)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(4 * 13 * 13, 10, bias=True)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(-1, 4 * 13 * 13) 
        x = self.fc(x)
        return x

# 2. 准备数据和训练 (仅 1 个 Epoch)
print("正在下载/加载 MNIST 数据集...")
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('./data', train=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

model = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

print("开始训练 (仅 1 个 Epoch)...")
model.train()
for batch_idx, (data, target) in enumerate(train_loader):
    optimizer.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()
    optimizer.step()
    if batch_idx % 200 == 0:
        print(f"进度: [{batch_idx * len(data)}/{len(train_loader.dataset)}]  Loss: {loss.item():.4f}")

# 3. 提取权重并导出为 C 语言头文件 (.h)
print("\n训练完成，正在导出 C 语言权重和测试图片...")
model.eval()

def write_c_array(f, name, tensor):
    flat_data = tensor.detach().numpy().flatten()
    f.write(f"const float {name}[{len(flat_data)}] = {{\n")
    for i, val in enumerate(flat_data):
        f.write(f"{val:.6f}f")
        if i < len(flat_data) - 1:
            f.write(", ")
        if (i + 1) % 10 == 0:
            f.write("\n")
    f.write("\n};\n\n")

with open("cnn_weights.h", "w") as f:
    f.write("#ifndef CNN_WEIGHTS_H\n#define CNN_WEIGHTS_H\n\n")
    write_c_array(f, "conv1_weight", model.conv1.weight)
    write_c_array(f, "conv1_bias", model.conv1.bias)
    write_c_array(f, "fc_weight", model.fc.weight)
    write_c_array(f, "fc_bias", model.fc.bias)
    f.write("#endif // CNN_WEIGHTS_H\n")

# 4. 导出一张测试图片用于 ZYNQ 端验证
test_img, test_label = test_dataset[0] 
with open("test_image.h", "w") as f:
    f.write("#ifndef TEST_IMAGE_H\n#define TEST_IMAGE_H\n\n")
    f.write(f"// 真值标签: {test_label}\n")
    write_c_array(f, "image_data", test_img)
    f.write("#endif // TEST_IMAGE_H\n")

print("大功告成！已在当前目录下生成 cnn_weights.h 和 test_image.h")