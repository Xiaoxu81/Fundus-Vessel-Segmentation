import os
import cv2
from scipy.interpolate import interp1d

# 数据集根目录
dataset_root = r"D:\My_Documents\eye_recognition\preprocessed_eye_diseases_fundus_images\seg_dataset"

# 加载图像数据和标签
data = []

def read_label(label_path):
    # 这里假设标签文件是文本文件，内容为类别的字符串表示，例如 "cat"、"dog" 等
    with open(label_path, 'r') as f:
        label = f.read().strip()  # 读取并去除末尾的换行符
    return label

for image_filename in os.listdir(os.path.join(dataset_root, "images")):
    # 读取图像
    image_path = os.path.join(dataset_root, "images", image_filename)
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像转换为RGB格式

    # 读取相应标签（假设标签文件与图像文件同名，但位于不同目录）
    label_path = os.path.join(dataset_root, "labels", image_filename)
    label = read_label(label_path)  # 这里的 read_label 函数应该根据您的数据格式实现

    # 将图像和标签添加到数据列表中
    data.append((image, label))

# 将数据列表作为您的数据集对象
dataset = data
