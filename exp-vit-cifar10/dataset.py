"""
数据集准备模块 - 复用 exp-cnn-cifar10 的 CIFAR-10 数据
"""

import os
import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

from config import (
    DATA_DIR, SHARED_DATA_DIR, BATCH_SIZE, NUM_WORKERS,
    AUGMENTATION, RANDOM_SEED, IMAGE_SIZE,
)


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_data_dir():
    """设置数据目录：优先复用 exp-cnn-cifar10 的数据"""
    os.makedirs(DATA_DIR, exist_ok=True)
    
    extract_dir = os.path.join(DATA_DIR, "cifar-10-batches-py")
    shared_extract = os.path.join(SHARED_DATA_DIR, "cifar-10-batches-py")
    
    # 如果 exp-cnn-cifar10 数据已存在，创建软链接复用
    if os.path.isdir(shared_extract) and not os.path.isdir(extract_dir):
        print(f"检测到 exp-cnn-cifar10 已有 CIFAR-10 数据，创建软链接复用...")
        os.symlink(shared_extract, extract_dir)
        print(f"  已链接: {extract_dir} -> {shared_extract}")
        return True
    
    # 如果本目录已有压缩包，需要解压
    tar_path = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
    if os.path.isfile(tar_path) and not os.path.isdir(extract_dir):
        import tarfile
        print("发现数据压缩包，正在解压...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=DATA_DIR, filter='data')
        print("解压完成")
        return True
    
    return os.path.isdir(extract_dir)


def get_transforms(train=True):
    """获取数据预处理变换（含 MixUp 等高阶增强）"""
    transform_list = []
    
    if train:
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
    
    # 随机擦除 (Random Erasing)
    if train and AUGMENTATION.get("random_erasing", False):
        transform_list.append(
            transforms.RandomErasing(
                p=AUGMENTATION.get("random_erasing_prob", 0.3),
                scale=(0.02, 0.1),
                ratio=(0.3, 3.3),
                value=0
            )
        )
    
    return transforms.Compose(transform_list)


def get_dataloaders(val_ratio=0.1, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """加载 CIFAR-10 数据集"""
    set_seed()
    
    # 检查/设置数据目录
    has_data = setup_data_dir()
    actual_data_dir = DATA_DIR if has_data else SHARED_DATA_DIR
    
    print("=" * 60)
    print("准备 CIFAR-10 数据集...")
    print(f"数据路径: {actual_data_dir}")
    print("=" * 60)
    
    # 训练集
    train_transform = get_transforms(train=True)
    full_train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=(not has_data),
        transform=train_transform
    )
    
    # 划分训练/验证集
    total_size = len(full_train_dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )
    print(f"训练集: {train_size} 张, 验证集: {val_size} 张")
    
    # 测试集
    test_transform = get_transforms(train=False)
    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=(not has_data),
        transform=test_transform
    )
    print(f"测试集: {len(test_dataset)} 张")
    
    # DataLoader
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    print(f"DataLoader 创建完成 (batch_size={batch_size})")
    return train_loader, val_loader, test_loader


def get_dataset_info():
    """打印数据集信息"""
    print("\n" + "=" * 60)
    print("CIFAR-10 数据集信息")
    print("=" * 60)
    print(f"类别数: 10 | 图像尺寸: 32×32 (RGB)")
    print(f"训练集: 50,000 张 | 测试集: 10,000 张")
    print(f"类别: airplane, automobile, bird, cat, deer, "
          f"dog, frog, horse, ship, truck")
    print("=" * 60)


if __name__ == "__main__":
    get_dataset_info()
    train_loader, val_loader, test_loader = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(f"批次形状: {images.shape}, 标签: {labels.shape}")
