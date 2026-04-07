from dataset import *
from UNet import *

import os
import sys
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import scipy


from metrics import *

import warnings
from sklearn.exceptions import UndefinedMetricWarning

# 忽略特定类型的警告
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


# ==================== 损失函数定义 ====================
class DiceLoss(nn.Module):
    """Dice Loss - 专门用于解决类别不平衡问题"""
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # 展平预测和目标
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        # 计算交集和并集
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        return 1 - dice


class BCEDiceLoss(nn.Module):
    """组合损失: BCE + Dice, 兼顾像素级准确性和整体区域重叠"""
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ==================== 训练配置 ====================
root = sys.path[0]
os.makedirs(os.path.join(root, "metrics_out"), exist_ok=True)  # 训练过程可视化图像保存路径
os.makedirs(os.path.join(root, "saved_models"), exist_ok=True)  # 保存模型

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# 初始化模型 输出通道为n_classes n_classes分类 如果要更改类别，可以直接设置n_classes的值
n_classes = 1
model = UNet(n_classes).to(device)

# 定义损失函数 - 更侧重Dice以提升IoU
loss_fn = BCEDiceLoss(bce_weight=0.3, dice_weight=0.7)  # 改为0.3:0.7
print('Loss function: BCEDiceLoss (BCE:0.3 + Dice:0.7)')

# 定义优化器
optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

# 学习率调度器 - 余弦退火，逐步降低学习率
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=50, eta_min=1e-6)

# 加载数据（启用数据增强）
batch_size = 4
train_loader = torch.utils.data.DataLoader(
    dataset=load_data(mode='train', augment=True),  # 训练集启用数据增强
    batch_size=batch_size, 
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    dataset=load_data(mode='test', augment=False),  # 测试集不使用数据增强
    batch_size=batch_size, 
    shuffle=False
)
print(f'Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}')
print(f'Data augmentation: Enabled for training')

epochs = 50  # 增加到50轮训练
threshold = 0.4  # 降低阈值，检测更多血管（原0.5）
print(f'Training epochs: {epochs}, Binary threshold: {threshold}')
train_loss = []  # 存储训练损失
test_loss = []   # 存储测试损失
train_accuracy = []  # 存储训练准确率
test_accuracy = []   # 存储测试准确率
train_iou = []  # 存储训练IoU
test_iou = []   # 存储测试IoU
train_se = []   # 存储训练Sensitivity
test_se = []    # 存储测试Sensitivity
train_dice = [] # 存储训练Dice
test_dice = []  # 存储测试Dice
best_iou = 0    # 存储最佳IoU
for epoch in range(epochs):
    print(f'***************************{epoch + 1}/{epochs}*****************************')

    '''Training'''
    model.train()
    batch_loss = 0
    y_true = []
    y_pred = []
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)

        y_true.append(labels)
        labels = labels.to(device)

        preds = model(images)  # 前向推理
        y_pred.append(preds.detach().cpu())

        # 计算loss值
        loss = loss_fn(preds, labels)

        loss.backward()
        optim.step()
        optim.zero_grad()

        batch_loss += loss.item()

    train_loss.append(batch_loss / (i + 1))
    print(f'Train:\nloss:{train_loss[-1]:.5f}')

    # 计算各项指标
    target = torch.cat(y_true, dim=0).view(-1).long()
    pred = torch.cat(y_pred, dim=0).view(-1)
    pred = torch.where(pred > threshold, 1, 0)  # 使用可调阈值
    iou = calculate_iou(pred, target).item()
    se = calculate_sensitivity(pred, target)
    accuracy = Accuracy(pred, target)
    confusion_matrix(pred, target, os.path.join(root, 'metrics_out', 'train_confusion_matrix.jpg'))

    dice = 2 * iou / (1 + iou) if iou > 0 else 0
    train_iou.append(iou)
    train_accuracy.append(accuracy)
    train_se.append(se)
    train_dice.append(dice)
    print('iou:', iou)
    print('dice:', round(dice, 4))
    print('accuracy:', accuracy)
    print('se:', se)

    '''Testing'''
    with torch.no_grad():
        model.eval()
        batch_loss = 0
        y_true = []
        y_pred = []
        for i, (images, labels) in enumerate(test_loader):
            images = images.to(device)

            y_true.append(labels)
            labels = labels.to(device)

            preds = model(images)  # 前向推理
            y_pred.append(preds.detach().cpu())

            # 计算loss值
            loss = loss_fn(preds, labels)

            batch_loss += loss.item()

        test_loss.append(batch_loss / (i + 1))
        print(f'Test:\nloss:{train_loss[-1]:.5f}')

        target = torch.cat(y_true, dim=0).view(-1).long()
        pred = torch.cat(y_pred, dim=0).view(-1)
        pred = torch.where(pred > threshold, 1, 0)  # 使用可调阈值
        iou = calculate_iou(pred, target).item()
        se = calculate_sensitivity(pred, target)
        accuracy = Accuracy(pred, target)
        confusion_matrix(pred, target, os.path.join(root, 'metrics_out', 'test_confusion_matrix.jpg'))

        dice = 2 * iou / (1 + iou) if iou > 0 else 0
        test_iou.append(iou)
        test_accuracy.append(accuracy)
        test_se.append(se)
        test_dice.append(dice)
        print('iou:', iou)
        print('dice:', round(dice, 4))
        print('accuracy:', accuracy)
        print('se:', se)

    # 保存泛化性能有提升的模型
    if test_iou[-1] >= best_iou:
        best_iou = test_iou[-1]
        torch.save(model.state_dict(), os.path.join(root, 'saved_models', 'UNet.pth'))
        print(f'Model saved! Best IoU: {best_iou:.4f}')

    # 更新学习率
    scheduler.step()
    current_lr = optim.param_groups[0]['lr']
    print(f'Learning rate: {current_lr:.6f}')

    # 绘制loss曲线
    x = list(range(epoch + 1))
    plt.plot(x, train_loss, c='r', label='train', alpha=0.7)
    plt.plot(x, test_loss, c='g', label='test', alpha=0.6)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid()
    plt.legend(loc='best')
    plt.savefig(os.path.join(root, 'metrics_out', 'loss.jpg'))
    plt.clf()

    # 绘制准确率变化曲线
    plt.plot(x, train_accuracy, c='r', label='train', alpha=0.7)
    plt.plot(x, test_accuracy, c='b', label='test', alpha=0.6)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid()
    plt.legend(loc='best')
    plt.savefig(os.path.join(root, 'metrics_out', 'accuracy.jpg'))
    plt.clf()

    # 绘制iou曲线
    plt.plot(x, train_iou, c='y', label='train', alpha=0.7)
    plt.plot(x, test_iou, c='g', label='test', alpha=0.6)
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.grid()
    plt.legend(loc='best')
    plt.savefig(os.path.join(root, 'metrics_out', 'iou.jpg'))
    plt.clf()

    # 绘制se曲线
    plt.plot(x, train_se, c='b', label='train', alpha=0.7)
    plt.plot(x, test_se, c='r', label='test', alpha=0.5)
    plt.xlabel('Epoch')
    plt.ylabel('SE')
    plt.grid()
    plt.legend(loc='best')
    plt.savefig(os.path.join(root, 'metrics_out', 'se.jpg'))
    plt.clf()

    # 绘制dice曲线
    plt.plot(x, train_dice, c='m', label='train', alpha=0.7)
    plt.plot(x, test_dice, c='c', label='test', alpha=0.6)
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.grid()
    plt.legend(loc='best')
    plt.savefig(os.path.join(root, 'metrics_out', 'dice.jpg'))
    plt.clf()
