import torch
import torch.nn.functional as F
import numpy as np

from eye.eye.train import y_pred, y_true


def calculate_accuracy(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return accuracy

def calculate_iou(y_pred, y_true):
    intersection = torch.logical_and(y_pred, y_true).sum().item()
    union = torch.logical_or(y_pred, y_true).sum().item()
    iou = intersection / union
    return iou

def calculate_f1_score(y_pred, y_true):
    epsilon = 1e-7
    true_positive = torch.logical_and(y_pred, y_true).sum().item()
    precision = true_positive / (y_pred.sum().item() + epsilon)
    recall = true_positive / (y_true.sum().item() + epsilon)
    f1_score = 2 * precision * recall / (precision + recall + epsilon)
    return f1_score

def calculate_recall(model, dataloader, num_classes):
    model.eval()
    recalls = torch.zeros(num_classes)
    counts = torch.zeros(num_classes)
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            for i in range(num_classes):
                true_positive = ((predicted == i) & (labels == i)).sum().item()
                total_true = (labels == i).sum().item()
                recalls[i] += true_positive
                counts[i] += total_true
    recalls = recalls / (counts + 1e-7)
    return recalls.mean().item()

# 将模型移动到 GPU 上（如果可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 使用示例：
# 计算准确率
accuracy = calculate_accuracy(model, train_loader)
print("Accuracy:", accuracy)

# 计算IoU、F1值和召回率
iou = calculate_iou(y_pred, y_true)
f1_score = calculate_f1_score(y_pred, y_true)
recall = calculate_recall(model, train_loader, num_classes=len(train_dataset.classes))

print("IoU:", iou)
print("F1 Score:", f1_score)
print("Recall:", recall)
