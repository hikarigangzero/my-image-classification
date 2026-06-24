"""
实验3: 基于卷积神经网络的特征学习实验
CIFAR-10 图像分类 - 配置文件
"""

import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ==================== 数据集配置 ====================
# CIFAR-10: 10类, 32x32 彩色图像
NUM_CLASSES = 10
IMAGE_SIZE = 32
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ==================== 模型配置 ====================
# 可选模型: "SimpleCNN", "ResNet18"
MODEL_NAME = "SimpleCNN"

# SimpleCNN 配置
CNN_CONFIG = {
    "conv_channels": [32, 64, 128],     # 每层卷积通道数
    "fc_units": [256, 128],             # 全连接层单元数
    "dropout_rate": 0.3,                # Dropout 比例
    "use_batch_norm": True,             # 是否使用 Batch Normalization
}

# ResNet18 配置 (使用 torchvision 预置模型适配 CIFAR-10)
RESNET_CONFIG = {
    "pretrained": False,
}

# ==================== 训练配置 ====================
BATCH_SIZE = 128
NUM_EPOCHS = 50
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

# 学习率调度
LR_STEP_SIZE = 15       # 每多少 epoch 衰减学习率
LR_GAMMA = 0.1          # 衰减因子

# 早停配置
EARLY_STOP_PATIENCE = 10

# ==================== 数据增强配置 ====================
AUGMENTATION = {
    "random_crop": True,          # 随机裁剪 (padding=4)
    "random_horizontal_flip": True,  # 随机水平翻转
    "random_rotation": 15,        # 随机旋转角度(度), None 表示不使用
    "normalize_mean": [0.4914, 0.4822, 0.4465],  # CIFAR-10 均值
    "normalize_std": [0.2470, 0.2435, 0.2616],   # CIFAR-10 标准差
}

# ==================== 其他配置 ====================
NUM_WORKERS = 4          # DataLoader 工作进程数
RANDOM_SEED = 42         # 随机种子
DEVICE = "cuda"          # 训练设备: "cuda" 或 "cpu"
