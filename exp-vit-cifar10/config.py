"""
实验4: 基于注意力机制的神经网络实验
CIFAR-10 图像分类 - Vision Transformer (ViT)
配置文件
"""

import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# CIFAR-10 数据集复用 exp-cnn-cifar10 的数据路径（如果已存在）
SHARED_DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "exp-cnn-cifar10", "data")

# ==================== 数据集配置 ====================
NUM_CLASSES = 10
IMAGE_SIZE = 32
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ==================== 模型配置 ====================
# 可选: "ViT-Tiny", "ViT-Small", "ViT-Base"
MODEL_NAME = "ViT-Tiny"

# ViT 模型参数
VIT_CONFIGS = {
    "ViT-Tiny": {
        "image_size": 32,
        "patch_size": 4,
        "embed_dim": 192,
        "depth": 6,
        "num_heads": 6,
        "mlp_ratio": 4,
        "dropout": 0.1,
        "attention_dropout": 0.1,
    },
    "ViT-Small": {
        "image_size": 32,
        "patch_size": 4,
        "embed_dim": 384,
        "depth": 8,
        "num_heads": 8,
        "mlp_ratio": 4,
        "dropout": 0.1,
        "attention_dropout": 0.1,
    },
    "ViT-Base": {
        "image_size": 32,
        "patch_size": 4,
        "embed_dim": 512,
        "depth": 12,
        "num_heads": 8,
        "mlp_ratio": 4,
        "dropout": 0.1,
        "attention_dropout": 0.1,
    },
}

# ==================== 训练配置 ====================
BATCH_SIZE = 128
NUM_EPOCHS = 80
LEARNING_RATE = 1e-3
MIN_LR = 1e-5
WEIGHT_DECAY = 5e-2
WARMUP_EPOCHS = 5         # 学习率预热轮数
LABEL_SMOOTHING = 0.1     # 标签平滑

# 学习率调度: Cosine Annealing
LR_SCHEDULER = "cosine"   # "cosine" 或 "step"

# 早停配置
EARLY_STOP_PATIENCE = 15

# ==================== 数据增强配置 ====================
AUGMENTATION = {
    "random_crop": True,
    "random_horizontal_flip": True,
    "random_rotation": 15,
    # 更强的数据增强 (ViT 对数据增强要求较高)
    "random_erasing": True,
    "random_erasing_prob": 0.3,
    "mixup_alpha": 0.2,    # MixUp 数据增强, None 表示不使用
    "normalize_mean": [0.4914, 0.4822, 0.4465],
    "normalize_std": [0.2470, 0.2435, 0.2616],
}

# ==================== 其他配置 ====================
NUM_WORKERS = 4
RANDOM_SEED = 42
DEVICE = "cuda"
AMP_ENABLED = True         # 自动混合精度训练，节省显存加速训练
