# 实验3: 基于卷积神经网络的特征学习实验

## 实验任务
CIFAR-10 图像分类 - 使用卷积神经网络 (CNN) 进行10类自然图像分类

## 项目结构

```
exp-cnn-cifar10/
├── config.py              # 配置文件 (模型参数、训练参数等)
├── dataset.py             # 数据集准备 (CIFAR-10 自动下载与预处理)
├── train.py               # 训练脚本 (模型训练、验证、保存)
├── eval.py                # 评估脚本 (准确率、混淆矩阵、特征可视化)
├── models/
│   ├── __init__.py
│   └── cnn.py             # CNN 模型定义 (SimpleCNN + ResNet18)
├── utils/
│   ├── __init__.py
│   └── train_utils.py     # 训练工具 (早停、学习率调度、可视化)
├── data/                  # CIFAR-10 数据集 (自动下载)
├── checkpoints/           # 模型检查点保存目录
├── results/               # 结果图表保存目录
└── requirements.txt       # Python 依赖
```

## 数据集

CIFAR-10 数据集:
- 10 个类别: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- 训练集: 50,000 张 32×32 彩色图像
- 测试集: 10,000 张 32×32 彩色图像
- 自动从 torchvision 下载

## 模型

### SimpleCNN (默认)
- 3 层卷积 (通道数: 32→64→128)
- Batch Normalization + ReLU + MaxPool
- 2 层全连接 + Dropout
- ~4M 参数量

### ResNet18 (可选)
- 适配 CIFAR-10 的 ResNet18
- 修改第一层卷积 kernel 7→3, 移除首个 MaxPool

在 `config.py` 中修改 `MODEL_NAME` 切换模型。

## 安装与运行

### 1. 激活 conda 环境
```bash
conda activate myPattern
```

### 2. 安装额外依赖 (如 scikit-learn)
```bash
pip install scikit-learn seaborn tqdm
```

### 3. (可选) 加速国外网站访问
```bash
source /etc/network_turbo
```

### 4. 训练模型
```bash
python train.py
```

训练过程会自动:
- 下载 CIFAR-10 数据集到 `data/` 目录
- 划分训练/验证集
- 训练并保存最佳模型到 `checkpoints/`
- 生成训练曲线图到 `results/training_curves.png`
- 保存训练日志到 `results/training_log.txt`

### 5. 评估与可视化
```bash
python eval.py
```

生成以下可视化结果:
- `results/confusion_matrix.png` - 混淆矩阵
- `results/predictions_visualization.png` - 预测样例展示
- `results/feature_maps.png` - 卷积特征图
- `results/conv_filters.png` - 卷积核权重可视化

## 主要配置参数

在 `config.py` 中可调整:

| 参数 | 默认值 | 说明 |
|------|--------|------|
| MODEL_NAME | SimpleCNN | 模型选择 |
| BATCH_SIZE | 128 | 批大小 |
| NUM_EPOCHS | 50 | 训练轮数 |
| LEARNING_RATE | 0.01 | 学习率 |
| WEIGHT_DECAY | 5e-4 | 权重衰减 |
| LR_STEP_SIZE | 15 | 学习率衰减步长 |
| EARLY_STOP_PATIENCE | 10 | 早停耐心值 |

## 实验结果示例

训练完成后查看 `results/` 目录下的图表和日志文件。
