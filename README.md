# U-Net + ResNet50 + CBAM: Medical Polyp Segmentation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**U-Net 息肉分割** — 基于 ResNet50 编码器 + CBAM 注意力机制的医学图像语义分割模型，在 Kvasir-SEG 数据集上达到 **Mean IoU 0.87**。

<p align="center">
  <img src="img/cell.png" width="45%" alt="息肉示例"/>
</p>

## 📋 项目特点

- **骨干网络**：ResNet50 预训练编码器，提取 5 层特征金字塔
- **注意力机制**：4 个解码层均嵌入 CBAM（Channel + Spatial Attention），增强边界感知
- **损失函数**：Focal Loss + Dice Loss + **Boundary Loss**（距离变换加权边界像素）
- **数据增强**：10 种纯 NumPy/OpenCV 实现，含弹性形变（U-Net 原论文核心增强）
- **混合精度训练**：AMP 自动混合精度，batch_size=8 在 RTX 4060 (8GB) 上运行
- **无损评估**：验证集/测试集 `augmentation=False`，确保评估确定性

## 🏗️ 模型架构

```
ResNet50 Encoder (5 stages)
    │
    ├── [1/2×] ──────────────────────────────┐
    ├── [1/4×] ─────────────────────┐         │
    ├── [1/8×] ───────────┐         │         │
    ├── [1/16×] ──┐       │         │         │
    │              │       │         │         │
    ▼              ▼       ▼         ▼         ▼
    [up4→CBAM] → [up3→CBAM] → [up2→CBAM] → [up1→CBAM] → Final Conv
```

| 模块 | 输入通道 | 输出通道 | CBAM |
|------|---------|---------|------|
| up4 | 2048→1024 | 512 | ✅ |
| up3 | 1024→512 | 256 | ✅ |
| up2 | 512→256 | 128 | ✅ |
| up1 | 256→128 | 64 | ✅ |

## 📊 实验指标

### 基线模型 (exp5, CE Loss only, 4 augmentations, 30 epochs)

| 指标 | 验证集 | 测试集 |
|------|--------|--------|
| Mean IoU | **0.87** | **0.87** |
| Pixel Accuracy | 0.95 | 0.95 |

### 改进模型 (exp13, Focal+Dice+Boundary Loss, 10 augmentations, 50 epochs)

> 🚧 待训练 — 预计 Mean IoU 突破 0.90

## 📁 项目结构

```
U-Net_medical/
├── train_medical.py          # 训练主脚本
├── val.py                    # 模型验证
├── predict.py                # 单图推理
├── model/
│   ├── resnet_backbone.py    # ResNet50 编码器 (Bottleneck)
│   ├── unet_resnet.py        # U-Net + CBAM 解码器
│   ├── unet_training.py      # Loss 函数 (CE/Focal/Dice/Boundary)
│   └── cbam.py               # CBAM 注意力模块
├── utils/
│   ├── dataloader_medical.py # 数据加载 + 10 种增强
│   ├── train_and_eval.py     # train_one_epoch / evaluate
│   └── utils_metrics.py      # IoU/PixelAcc 等指标
├── weights/                  # 预训练权重 (gitignored)
└── run/                      # 实验输出 (gitignored)
```

## 🚀 快速开始

### 环境要求

- Python 3.10+, PyTorch 2.0+
- CUDA 11.8+ (GPU 训练)
- 8GB+ VRAM (RTX 3060 及以上)

### 安装依赖

```bash
conda create -n pytorch python=3.10
conda activate pytorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python pillow numpy tqdm matplotlib
```

### 数据准备

下载 [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) 数据集（1000 张息肉图像 + 掩码），解压到项目根目录：

```
Kvasir-SEG/
├── images/       # 1000 张 .jpg
└── masks/        # 1000 张 .png 掩码
```

### 训练

```bash
python train_medical.py --epochs 50 --batch-size 8
```

结果保存到 `run/train/exp*/`，包含最佳模型权重和训练曲线。

### 推理

```bash
python predict.py --weights run/train/exp5/weights/best_model_1.pth --image img/cell.png
```

## 📝 技术细节

### 10 种数据增强

| 增强方法 | 概率 | 说明 |
|---------|------|------|
| 缩放 + 宽高比抖动 | 100% | 0.5×–1.5× |
| 90° 旋转 | 50% | 保持标签不变 |
| 小角度旋转 | 30% | ±20° |
| 水平/垂直翻转 | 50%/50% | 解剖对称性 |
| 高斯模糊 | 30% | σ 自适应 |
| 高斯噪声 | 30% | σ ≤ 15 |
| 亮度/对比度 | 50% | 光照变化 |
| 弹性形变 | 30% | U-Net 原论文增强 |
| HSV 抖动 | 100% | 色调/饱和度 |

### 损失函数设计

- **Focal Loss** (α=0.5, γ=2)：聚焦难分样本，缓解前景-背景不平衡
- **Dice Loss**：直接优化 IoU 指标
- **Boundary Loss**：对 mask 边界像素加权，提升分割边缘精度

## 📄 许可证

MIT License

## 🙏 参考

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521)
- [Kvasir-SEG: A Segmented Polyp Dataset](https://datasets.simula.no/kvasir-seg/)
- [Boundary Loss for Medical Image Segmentation](https://arxiv.org/abs/1812.00542)
