import cv2
import os
import sys
import torch
import torch.utils.data
import matplotlib.pyplot as plt
import numpy as np
import random
import math
from PIL import Image, ImageFilter
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


class load_data(torch.utils.data.Dataset):
    def __init__(self, mode='train', augment=True):
        super(load_data, self).__init__()

        self.mode = mode
        self.augment = augment and (mode == 'train')  # 仅训练集使用数据增强

        root = sys.path[0]
        dataset = []  # 存储图像和掩码的路径
        for i in range(0, 200):
            image_path = os.path.join(root, 'FundusVessels', 'Images', f'{i}.jpg')
            mask_path = os.path.join(root, 'FundusVessels', 'Annotations', f'{i}.png')
            dataset.append((image_path, mask_path))

        self.images = dataset

        if mode == 'train':
            self.images = self.images[:int(len(self.images) * 0.8)]
        elif mode == 'test':
            self.images = self.images[int(len(self.images) * 0.8):]

        # 基础变换（训练和测试都使用）
        self.base_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

        # 颜色增强（仅用于图像，不用于mask）
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
            hue=0.05
        )

    def __len__(self):
        return len(self.images)

    def _sync_transform(self, image, mask):
        """对图像和mask进行同步的几何变换"""
        # 随机水平翻转
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # 随机垂直翻转
        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        # 随机旋转 (0, 90, 180, 270度)
        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)

        # 随机仿射变换（轻微平移和缩放）
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            translate = (random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1))
            scale = random.uniform(0.9, 1.1)
            image = TF.affine(image, angle=angle, translate=(int(translate[0]*256), int(translate[1]*256)), 
                            scale=scale, shear=0)
            mask = TF.affine(mask, angle=angle, translate=(int(translate[0]*256), int(translate[1]*256)), 
                           scale=scale, shear=0)

        return image, mask

    def __getitem__(self, index):
        image_path, mask_path = self.images[index]
        image = Image.open(image_path).convert('RGB')
        mask = cv2.imread(mask_path, 0) * 255
        mask = Image.fromarray(mask)

        # 先Resize到统一尺寸
        image = transforms.Resize((256, 256))(image)
        mask = transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST)(mask)

        # 数据增强（仅训练集）
        if self.augment:
            # 同步几何变换
            image, mask = self._sync_transform(image, mask)
            # 颜色增强（仅对图像）
            image = self.color_jitter(image)

        # 转换为Tensor
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)

        # mask二值化
        mask = torch.where(mask > 0.5, 1., 0.).float()

        return image, mask


if __name__ == '__main__':
    dataset = load_data(mode='test')
    image, mask = dataset[10]
    transform = transforms.Compose([
        transforms.Resize((256, 256)),  # 缩放尺寸
        transforms.ToTensor(),  # 会除以255归一化
    ])
    image = transform(image)
    mask = transform(mask)
    mask = torch.where(mask > 0.5, 1., 0.).float()

    print(image.dtype, image.shape, image.max(), image.min(), image.mean(), image.std())
    print(mask.shape, mask.max(), mask.min())
    img = cv2.imread(os.path.join(sys.path[0], 'FundusVessels/Annotations/0.png'), 0)
    plt.imshow(img, cmap=plt.cm.gray)
    plt.show()
