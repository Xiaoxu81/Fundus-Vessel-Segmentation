import torch
import torch.nn.functional as F
from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

#用于评估性能
def calculate_iou(pred, gt):
    # 计算交集
    intersection = torch.logical_and(pred, gt)

    # 计算并集
    union = torch.logical_or(pred, gt) + 1e-7

    # 计算IoU
    iou = torch.sum(intersection) / torch.sum(union)

    return iou


# SE 与召回率是一样的
def calculate_sensitivity(pred, target):
    pred = pred.numpy()
    target = target.numpy()

    Sensitivity = metrics.recall_score(target, pred, average='weighted')

    return Sensitivity


def Accuracy(pred, target):
    correct = (pred == target).sum()
    accuracy = correct / target.shape[0]

    return accuracy.item()


# 绘制混淆矩阵（使用sklearn替代scikitplot）
def confusion_matrix(pred, target, save_path):
    pred = pred.numpy()
    target = target.numpy()

    cm = metrics.confusion_matrix(target, pred, normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Background', 'Vessel'])
    disp.plot(cmap='Blues', values_format='.2f')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    plt.clf()
