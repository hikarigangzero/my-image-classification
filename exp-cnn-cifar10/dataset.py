"""
数据集准备模块
使用 torchvision 自动下载 CIFAR-10 数据集，并进行数据预处理和增强
数据集优先从国内镜像下载，避免官方源速度慢的问题
"""

import os
import sys
import subprocess
import hashlib
import tarfile
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import random
import numpy as np

from config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS, AUGMENTATION, 
    RANDOM_SEED, IMAGE_SIZE
)

# CIFAR-10 数据集信息
CIFAR10_FILENAME = "cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_EXTRACTED_DIR = "cifar-10-batches-py"

# 多个下载镜像源（按优先级排序，国内优先）
CIFAR10_MIRRORS = [
    # Hugging Face 镜像 (network_turbo 加速)
    "https://huggingface.co/datasets/cifar10/resolve/main/cifar-10-python.tar.gz",
    # 官方源
    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
]


def set_seed(seed=RANDOM_SEED):
    """固定随机种子以确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(train=True):
    """
    获取数据预处理变换
    
    Args:
        train: 是否为训练集 (训练集包含数据增强)
    
    Returns:
        torchvision.transforms.Compose
    """
    transform_list = []
    
    if train:
        # ---- 训练集数据增强 ----
        if AUGMENTATION.get("random_crop", False):
            transform_list.append(transforms.RandomCrop(IMAGE_SIZE, padding=4))
        if AUGMENTATION.get("random_horizontal_flip", False):
            transform_list.append(transforms.RandomHorizontalFlip())
        if AUGMENTATION.get("random_rotation", None) is not None:
            transform_list.append(
                transforms.RandomRotation(AUGMENTATION["random_rotation"])
            )
    
    transform_list.append(transforms.ToTensor())
    transform_list.append(
        transforms.Normalize(
            mean=AUGMENTATION["normalize_mean"],
            std=AUGMENTATION["normalize_std"]
        )
    )
    
    return transforms.Compose(transform_list)


def md5_checksum(filepath):
    """计算文件的 MD5 校验值"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def download_cifar10(data_dir=DATA_DIR):
    """
    从国内镜像预下载 CIFAR-10 数据集。
    如果数据已存在且校验通过则跳过下载。
    
    Args:
        data_dir: 数据存储目录
    
    Returns:
        bool: 下载成功返回 True
    """
    os.makedirs(data_dir, exist_ok=True)
    
    tar_path = os.path.join(data_dir, CIFAR10_FILENAME)
    extract_dir = os.path.join(data_dir, CIFAR10_EXTRACTED_DIR)
    
    # 如果已解压，直接返回
    if os.path.isdir(extract_dir):
        print(f"数据集已存在: {extract_dir}")
        return True
    
    # 如果 tar.gz 文件已存在且校验通过，直接解压
    if os.path.exists(tar_path):
        if md5_checksum(tar_path) == CIFAR10_MD5:
            print(f"数据集压缩包已存在且校验通过，正在解压...")
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(path=data_dir, filter='data')
            return True
        else:
            print(f"压缩包校验失败，重新下载...")
            os.remove(tar_path)
    
    # 从镜像下载
    print(f"开始下载 CIFAR-10 数据集 (~170MB)...")
    for idx, url in enumerate(CIFAR10_MIRRORS, 1):
        print(f"  尝试镜像 {idx}/{len(CIFAR10_MIRRORS)}: {url}")
        try:
            # 使用 wget 下载（支持断点续传和进度条）
            result = subprocess.run(
                ["wget", "-c", "-O", tar_path, "--timeout=30", "-t", "3",
                 "--progress=bar:force:noscroll", url],
                capture_output=False,
                timeout=600
            )
            if result.returncode == 0 and os.path.exists(tar_path):
                # 校验 MD5
                file_md5 = md5_checksum(tar_path)
                if file_md5 == CIFAR10_MD5:
                    print(f"  下载成功! MD5 校验通过")
                    # 解压
                    print(f"正在解压数据集...")
                    with tarfile.open(tar_path, "r:gz") as tar:
                        tar.extractall(path=data_dir, filter='data')
                    print(f"数据集解压完成")
                    return True
                else:
                    print(f"  MD5 校验失败 (expected: {CIFAR10_MD5[:8]}..., got: {file_md5[:8]}...), 尝试下一个镜像")
                    os.remove(tar_path)
            else:
                print(f"  下载失败，尝试下一个镜像...")
        except subprocess.TimeoutExpired:
            print(f"  下载超时，尝试下一个镜像...")
        except Exception as e:
            print(f"  下载出错: {e}，尝试下一个镜像...")
    
    # 所有镜像都失败，使用 torchvision 自带的下载（作为后备）
    print("所有镜像下载失败，回退到 torchvision 自带下载...")
    return False


def get_dataloaders(val_ratio=0.1, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """
    加载 CIFAR-10 数据集并返回 DataLoader
    
    CIFAR-10 数据集:
    - 训练集: 50,000 张图像
    - 测试集: 10,000 张图像
    
    Args:
        val_ratio: 从训练集中划分的验证集比例
        batch_size: 批大小
        num_workers: 数据加载工作进程数
    
    Returns:
        train_loader, val_loader, test_loader
    """
    set_seed()
    
    # 确保数据目录存在
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print("=" * 60)
    print("准备 CIFAR-10 数据集...")
    print(f"数据存储路径: {DATA_DIR}")
    print("=" * 60)
    
    # 先尝试从国内镜像预下载
    mirror_success = download_cifar10(DATA_DIR)
    # mirror_success=False 时 torchvision 会自己下载
    
    # ---- 下载训练集 ----
    train_transform = get_transforms(train=True)
    full_train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=train_transform
    )
    
    # ---- 划分训练集和验证集 ----
    total_size = len(full_train_dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size
    
    train_dataset, val_dataset = random_split(
        full_train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    
    print(f"训练集: {train_size} 张, 验证集: {val_size} 张")
    
    # ---- 下载测试集 ----
    test_transform = get_transforms(train=False)
    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=test_transform
    )
    print(f"测试集: {len(test_dataset)} 张")
    
    # ---- 创建 DataLoader ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"DataLoader 创建完成 (batch_size={batch_size})")
    return train_loader, val_loader, test_loader


def get_dataset_info():
    """获取数据集统计信息"""
    print("\n" + "=" * 60)
    print("CIFAR-10 数据集信息")
    print("=" * 60)
    print(f"类别数: 10")
    print(f"图像尺寸: 32×32 像素 (RGB)")
    print(f"训练集: 50,000 张")
    print(f"测试集: 10,000 张")
    print(f"类别: airplane, automobile, bird, cat, deer, "
          f"dog, frog, horse, ship, truck")
    print("=" * 60)


if __name__ == "__main__":
    # 测试数据集加载
    get_dataset_info()
    train_loader, val_loader, test_loader = get_dataloaders()
    
    # 查看一批数据
    images, labels = next(iter(train_loader))
    print(f"\n一个批次的图像张量形状: {images.shape}")
    print(f"标签张量形状: {labels.shape}")
    print(f"标签示例: {labels[:10].tolist()}")
