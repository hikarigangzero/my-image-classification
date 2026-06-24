# 实验4: 基于注意力机制的神经网络实验

## 实验任务
CIFAR-10 图像分类 - 使用 Vision Transformer (ViT) 进行图像分类

## 项目结构

```
exp-vit-cifar10/
├── config.py              # 配置文件
├── dataset.py             # 数据集准备 (复用 exp-cnn-cifar10 的 CIFAR-10)
├── train.py               # 训练脚本
├── eval.py                # 评估脚本 (含注意力图可视化)
├── models/
│   ├── __init__.py
│   └── vit.py             # Vision Transformer 模型 (从头实现)
├── utils/
│   ├── __init__.py
│   └── train_utils.py     # 训练工具 (MixUp、余弦退火、AMP等)
├── data/                  # 自动链接到 exp-cnn-cifar10/data/
├── checkpoints/           # 模型保存目录
├── results/               # 结果图表目录
└── README.md
```

## 模型

### Vision Transformer (ViT)
从头实现的 ViT，清晰展示注意力机制的每个组件：

| 组件 | 说明 |
|------|------|
| Patch Embedding | 将 32×32 图像切分为 4×4 patches → 64 个 tokens |
| Position Encoding | 可学习的位置编码 |
| Multi-Head Self-Attention | 核心注意力计算 |
| MLP | 前馈网络 |
| CLS Token | 用于最终分类的特殊 token |

可选模型规模：

| 模型 | embed_dim | depth | heads | 参数量 |
|------|-----------|-------|-------|--------|
| ViT-Tiny | 192 | 6 | 6 | ~2.8M |
| ViT-Small | 384 | 8 | 8 | ~12.0M |
| ViT-Base | 512 | 12 | 8 | ~30.8M |

## 运行

```bash
# 激活环境
conda activate myPattern

# 训练 (数据集自动复用 exp-cnn-cifar10)
cd /root/autodl-tmp/exp-vit-cifar10
python train.py

# 评估
python eval.py
```

## 特色功能

- **MixUp 数据增强** - 提升 ViT 泛化能力
- **Cosine Warmup 调度** - Transformer 训练的标配
- **自动混合精度 (AMP)** - 节省显存、加速训练
- **注意力图可视化** - 直观展示 Transformer 如何关注图像不同区域
- **Label Smoothing** - 防止过拟合

## 与 CNN (实验3) 的对比

| 特性 | CNN (实验3) | ViT (实验4) |
|------|-------------|-------------|
| 归纳偏置 | 局部性、平移不变性 | 弱归纳偏置 |
| 感受野 | 逐层扩大 | 全局 (每层都是) |
| 参数量 | 0.65M | 2.8M |
| 数据需求 | 较少 | 较多 (需要数据增强) |
