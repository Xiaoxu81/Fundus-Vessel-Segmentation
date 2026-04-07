import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# 定义分类模型
class SimpleClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SimpleClassifier, self).__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 将输入数据展平成二维张量
        x = self.fc(x)
        return x

# 加载数据
data_transform = transforms.Compose([
    transforms.Resize((256, 256)),  # 调整图像大小为 256x256
    transforms.ToTensor(),  # 将图像转换为张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 标准化图像
])

train_dataset = ImageFolder(r'D:\My_Documents\eye_recognition\preprocessed_eye_diseases_fundus_images\seg_dataset',
                            transform=data_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 保存分类模型
def save_model(model, path):
    torch.save(model.state_dict(), path)

# 训练分类模型
def train_model(model, train_loader, criterion, optimizer, num_epochs=20):
    for epoch in range(num_epochs):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = model(inputs)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 10 == 0:
                print('[Epoch %d, Batch %d] Loss: %.3f' %
                      (epoch + 1, i + 1, running_loss / 10))
                running_loss = 0.0

    print("Finished Training")

# 预测图像
def predict_image(model, image_tensor):
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        return predicted.item()


import torch


def evaluate_model(model, inputs, labels):
    # 将模型设置为评估模式
    model.eval()

    # 前向传播
    with torch.no_grad():
        outputs = model(inputs)

    # 预测的标签
    _, predicted = torch.max(outputs, 1)

    # 计算准确率
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    accuracy = correct / total

    # 计算IoU
    intersection = torch.logical_and(predicted, labels).sum().item()
    union = torch.logical_or(predicted, labels).sum().item()
    iou = intersection / union

    # 计算召回率
    true_positive = (predicted * labels).sum().item()
    actual_positive = labels.sum().item()
    recall = true_positive / actual_positive

    return accuracy, iou, recall
