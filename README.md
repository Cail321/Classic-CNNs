# Classic CNN Architectures — PyTorch Implementations

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

从零实现的经典卷积神经网络，每个模型包含完整的 `model.py`（网络结构）、`train.py`（训练）、`test.py`（测试）。均基于 PyTorch，在 FashionMNIST / CIFAR-10 上验证。

## 📁 模型列表

| 模型 | 论文 | 核心创新 | 数据集 |
|------|------|---------|--------|
| **LeNet** | LeCun 1998 | 卷积+池化的开山之作 | FashionMNIST |
| **AlexNet** | Krizhevsky 2012 | ReLU + Dropout + GPU | FashionMNIST |
| **VGG16** | Simonyan 2014 | 3×3 卷积核堆叠 | FashionMNIST |
| **GoogLeNet** | Szegedy 2014 | Inception 多尺度并行 | FashionMNIST |
| **ResNet18** | He 2015 | 残差连接 (Skip Connection) | CIFAR-10 |
| **Transformer** | Vaswani 2017 | Self-Attention + Beam Search | 翻译任务 |

## 🏗️ 项目结构

```
Classic-CNNs/
├── AlexNet/
│   ├── model.py    # 5 conv + 3 fc
│   ├── train.py    # 训练脚本
│   └── test.py     # 测试脚本
├── VGG16/
│   ├── model.py    # 13 conv (3×3) + 3 fc
│   ├── train.py
│   └── test.py
├── GoogLeNet/
│   ├── model.py    # Inception 模块
│   └── train.py
├── ResNet18/
│   ├── model.py    # BasicBlock + Skip Connection
│   ├── train.py
│   └── test.py
├── LeNet/
│   ├── model.py    # 2 conv + 3 fc
│   ├── train.py
│   └── test.py
└── Transformer/
    ├── model.py         # Multi-Head Attention + Encoder-Decoder
    ├── beam_decoder.py  # Beam Search 解码
    ├── translate.py     # 推理脚本
    └── config.py        # 超参数
```

## 🎯 学习要点

通过这 6 个模型的复现，可以深入理解 CNN 架构演进的核心思想：

- **LeNet → AlexNet**：ReLU 替代 Sigmoid、Dropout 防过拟合、数据增强
- **AlexNet → VGG16**：小卷积核 (3×3) 堆叠替代大卷积核，更深的网络
- **VGG16 → GoogLeNet**：Inception 模块，多尺度特征并行提取，1×1 卷积降维
- **GoogLeNet → ResNet18**：残差连接解决深层网络梯度消失，使 152 层训练成为可能
- **CNN → Transformer**：Self-Attention 替代卷积，全局感受野，位置编码

## 🚀 快速运行

```bash
# LeNet on FashionMNIST
cd LeNet
python train.py
python test.py
```

每个模型文件夹独立运行，自动下载数据集。

## 📄 许可证

MIT License
