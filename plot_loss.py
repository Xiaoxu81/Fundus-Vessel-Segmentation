import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from classify import SimpleClassifier, train_dataset, train_model
from eye.eye.using import loss_values

# 加载模型
input_size = 3 * 256 * 256
num_classes = len(train_dataset.classes)

model = SimpleClassifier(input_size, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 定义记录参数的列表
accuracy_values = []
iou_values = []
recall_values = []

# 训练模型
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


def evaluate_model(model, inputs, labels):
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    accuracy = correct / total
    intersection = torch.logical_and(predicted, labels).sum().item()
    union = torch.logical_or(predicted, labels).sum().item()
    iou = intersection / union
    true_positive = (predicted * labels).sum().item()
    actual_positive = labels.sum().item()
    recall = true_positive / actual_positive
    return accuracy, iou, recall


for epoch in range(10):
    model.train()
    running_loss = 0.0
    epoch_accuracy = 0.0
    epoch_iou = 0.0
    epoch_recall = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        # 计算评估指标
        accuracy, iou, recall = evaluate_model(model, inputs, labels)
        epoch_accuracy += accuracy
        epoch_iou += iou
        epoch_recall += recall

    # 计算平均评估指标
    epoch_accuracy /= len(train_loader)
    epoch_iou /= len(train_loader)
    epoch_recall /= len(train_loader)

    # 记录评估指标
    accuracy_values.append(epoch_accuracy)
    iou_values.append(epoch_iou)
    recall_values.append(epoch_recall)

    # 输出并打印损失值和评估指标
    print(
        f"Epoch [{epoch + 1}/10], Loss: {running_loss / len(train_loader)}, Accuracy: {epoch_accuracy}, IoU: {epoch_iou}, Recall: {epoch_recall}")

# 绘制损失值和评估指标图像
plt.figure(figsize=(10, 5))

# 损失值图像
plt.subplot(1, 2, 1)
plt.plot(range(1, 11), loss_values, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.grid(True)

# 评估指标图像
plt.subplot(1, 2, 2)
plt.plot(range(1, 11), accuracy_values, marker='o', label='Accuracy')
plt.plot(range(1, 11), iou_values, marker='o', label='IoU')
plt.plot(range(1, 11), recall_values, marker='o', label='Recall')
plt.xlabel('Epoch')
plt.ylabel('Metrics')
plt.title('Training Metrics Over Epochs')
plt.legend()
plt.grid(True)

plt.show()
