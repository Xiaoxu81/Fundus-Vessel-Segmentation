# 眼底血管分割 —— 基于 UNet 的医学图像语义分割

基于 PyTorch 实现的 UNet 语义分割网络，用于眼底图像中视网膜血管的自动分割。项目针对医学图像中血管像素占比低（约10%）导致的**类别不平衡问题**，采用 BCEDiceLoss 组合损失函数进行优化。

## 项目效果

| 指标 | 数值 |
|------|------|
| **IoU** | 0.6449 |
| **Accuracy** | 94.78% |
| **Sensitivity** | 94.78% |

<div align="center">

### 预测结果示例

<img src="result/predict.jpg" width="600"/>

### 训练过程

| Loss 曲线 | IoU 曲线 |
|:-:|:-:|
| <img src="metrics_out/loss.jpg" width="300"/> | <img src="metrics_out/iou.jpg" width="300"/> |

| Accuracy 曲线 | Sensitivity 曲线 |
|:-:|:-:|
| <img src="metrics_out/accuracy.jpg" width="300"/> | <img src="metrics_out/se.jpg" width="300"/> |

| 训练混淆矩阵 | 测试混淆矩阵 |
|:-:|:-:|
| <img src="metrics_out/train_confusion_matrix.jpg" width="300"/> | <img src="metrics_out/test_confusion_matrix.jpg" width="300"/> |

</div>

## 网络架构

采用经典 **UNet** 编码器-解码器结构，通过跳跃连接（Skip Connection）融合浅层空间信息和深层语义信息：

```
输入 (3, 256, 256)
    │
    ├── Encoder1: 3  → 32  (DoubleConv)           256×256
    ├── Encoder2: 32 → 64  (MaxPool + DoubleConv)  128×128
    ├── Encoder3: 64 → 128 (MaxPool + DoubleConv)   64×64
    ├── Encoder4: 128→ 256 (MaxPool + DoubleConv)   32×32
    │
    ├── Bottleneck: 256→512 (MaxPool + DoubleConv)  16×16
    │
    ├── Decoder4: 512+256→256 (UpConv + DoubleConv) 32×32
    ├── Decoder3: 256+128→128 (UpConv + DoubleConv) 64×64
    ├── Decoder2: 128+64 → 64 (UpConv + DoubleConv) 128×128
    ├── Decoder1: 64+32  → 32 (UpConv + DoubleConv) 256×256
    │
    └── Output: 32→1 (1x1 Conv + Sigmoid)
输出 (1, 256, 256)
```

## 关键技术

### 1. BCEDiceLoss 组合损失函数
针对血管像素仅占约 10% 的类别不平衡问题，采用 BCE 与 Dice Loss 加权组合（0.3:0.7），BCE 保证像素级准确性，Dice Loss 优化区域重叠度。

### 2. 数据增强
对图像和掩码进行**同步几何变换**，确保标签一致性：
- 随机水平/垂直翻转
- 随机 90°/180°/270° 旋转
- 随机仿射变换（±15° 旋转、±10% 平移、0.9-1.1 缩放）
- 颜色抖动（仅对图像，不对掩码）

### 3. 训练策略
- 优化器：AdamW（lr=1e-4, weight_decay=1e-4）
- 学习率调度：CosineAnnealingLR（T_max=50, eta_min=1e-6）
- 二值化阈值：0.4（针对血管占比低进行调整）
- 训练轮数：50 epochs

## 项目结构

```
├── UNet.py              # UNet 网络架构定义
├── train.py             # 模型训练脚本（含 BCEDiceLoss 定义）
├── predict.py           # 模型预测脚本
├── dataset.py           # 数据集加载与数据增强
├── metrics.py           # 评估指标（IoU、Sensitivity、混淆矩阵）
├── accuracy.py          # 准确率与 F1 计算工具
├── plot_loss.py         # 训练曲线可视化
├── read_data.py         # 数据读取工具
├── imshow.py            # 图像快速预览
├── classify.py          # 眼病分类器（辅助模块）
├── using.py             # 训练辅助工具
├── requirements.txt     # 项目依赖
├── metrics_out/         # 训练指标图表输出
├── result/              # 预测结果输出
└── saved_models/        # 模型权重保存目录
```

## 快速开始

### 环境要求

- Python 3.11
- PyTorch 2.8.0（支持 CUDA 12.6 GPU 加速）
- NVIDIA GPU（推荐，RTX 4060 实测可用）

### 安装依赖

```bash
pip install -r requirements.txt

# 如需 GPU 加速，安装 CUDA 版 PyTorch：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### 数据集准备

将眼底血管数据集放置于 `FundusVessels/` 目录下：

```
FundusVessels/
├── Images/         # 原始眼底图像（200张）
└── Annotations/    # 血管掩码标注（对应标注）
```

### 训练模型

```bash
python train.py
```

### 预测

```bash
python predict.py
```

预测结果保存在 `result/predict.jpg`。

## 技术栈

- **深度学习框架**：PyTorch
- **网络架构**：UNet
- **损失函数**：BCEDiceLoss（BCE + Dice Loss）
- **评估指标**：IoU、Accuracy、Sensitivity、混淆矩阵
- **数据处理**：OpenCV、Pillow、torchvision
- **可视化**：Matplotlib
