"""
评估与可视化脚本
功能:
1. 测试集评估 (整体准确率 + 各类别准确率)
2. 混淆矩阵可视化
3. 预测结果可视化
4. 卷积特征图可视化

运行方式:
    conda activate myPattern
    python eval.py
"""

import os
import sys
import random
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_NAME, CNN_CONFIG, RESNET_CONFIG, NUM_CLASSES, CIFAR10_CLASSES,
    CHECKPOINT_DIR, RESULTS_DIR, DEVICE, RANDOM_SEED, BATCH_SIZE, NUM_WORKERS,
    AUGMENTATION,
)
from models.cnn import create_model
from dataset import get_transforms, set_seed
from utils.train_utils import evaluate as evaluate_metric
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def get_device():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device):
    """加载训练好的模型"""
    if MODEL_NAME == "SimpleCNN":
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES, **CNN_CONFIG)
    elif MODEL_NAME == "ResNet18":
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES, **RESNET_CONFIG)
    else:
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)
    
    model = model.to(device)
    
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型: {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}, Best Val Acc: {checkpoint['best_acc']:.2f}%")
    else:
        print(f"警告: 未找到检查点 {checkpoint_path}, 将使用未训练的模型")
    
    model.eval()
    return model


def evaluate_per_class(model, test_loader, device):
    """
    计算每个类别的准确率
    """
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            
            c = predicted.eq(labels)
            for i in range(len(labels)):
                label = labels[i].item()
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    # 打印各类别准确率
    print("\n各类别准确率:")
    print("-" * 50)
    for i in range(NUM_CLASSES):
        acc = 100 * class_correct[i] / class_total[i]
        bar = '█' * int(acc / 5) + '░' * (20 - int(acc / 5))
        print(f"  {CIFAR10_CLASSES[i]:<12s} {bar} {acc:.2f}% ({class_correct[i]}/{class_total[i]})")
    
    overall = 100 * sum(class_correct) / sum(class_total)
    print("-" * 50)
    print(f"  整体准确率: {overall:.2f}%")
    
    return class_correct, class_total, all_preds, all_labels


def plot_confusion_matrix(all_labels, all_preds, save_path):
    """
    绘制混淆矩阵
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    
    ax.set(
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        xlabel='Predicted Label',
        ylabel='True Label',
        title='Confusion Matrix (Normalized)',
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # 在单元格中添加数值
    thresh = cm_normalized.max() / 2.
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm_normalized[i, j] > 0.01:
                ax.text(j, i, f'{cm_normalized[i, j]:.2f}',
                        ha='center', va='center',
                        color='white' if cm_normalized[i, j] > thresh else 'black',
                        fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")


def visualize_predictions(model, test_loader, device, num_samples=20, save_path=None):
    """
    可视化模型预测结果：展示若干样本及其预测标签
    绿色标题 = 预测正确, 红色标题 = 预测错误
    """
    model.eval()
    
    # 获取一批数据
    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]
    
    with torch.no_grad():
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        confidences, predicted = probs.max(1)
    
    # 反归一化 (CIFAR-10 标准化参数)
    mean = torch.tensor(AUGMENTATION["normalize_mean"]).view(3, 1, 1)
    std = torch.tensor(AUGMENTATION["normalize_std"]).view(3, 1, 1)
    images_denorm = images.cpu() * std + mean
    images_denorm = images_denorm.clamp(0, 1)
    
    # 绘制
    rows = (num_samples + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        img = images_denorm[i].permute(1, 2, 0).numpy()
        ax.imshow(img)
        
        true_label = CIFAR10_CLASSES[labels[i].item()]
        pred_label = CIFAR10_CLASSES[predicted[i].item()]
        conf = confidences[i].item()
        
        correct = (predicted[i] == labels[i])
        color = 'green' if correct else 'red'
        symbol = '✓' if correct else '✗'
        
        ax.set_title(f'{symbol} True: {true_label}\nPred: {pred_label} ({conf:.2f})',
                     color=color, fontsize=9)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"预测可视化已保存至: {save_path}")
    plt.close()


def visualize_feature_maps(model, device, save_path=None):
    """
    可视化 CNN 第一层卷积核的特征图
    展示模型学到了什么样的底层特征
    """
    model.eval()
    
    # 获取一张测试图像
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=AUGMENTATION["normalize_mean"],
                std=AUGMENTATION["normalize_std"]
            )
        ])
    )
    
    # 选一张图像
    idx = random.randint(0, len(test_dataset) - 1)
    image, label = test_dataset[idx]
    image = image.unsqueeze(0).to(device)
    
    # 提取第一层卷积的特征
    with torch.no_grad():
        first_conv = model.conv_layers[0]  # 第一个 Conv2d 层
        features = first_conv(image)
    
    features = features.squeeze(0).cpu()
    num_features = min(features.size(0), 32)
    
    # 绘制特征图
    rows = (num_features + 7) // 8
    fig, axes = plt.subplots(rows, 8, figsize=(16, 2 * rows))
    axes = axes.flatten()
    
    for i in range(num_features):
        ax = axes[i]
        feature_map = features[i].numpy()
        # 归一化到 [0, 1]
        f_min, f_max = feature_map.min(), feature_map.max()
        if f_max > f_min:
            feature_map = (feature_map - f_min) / (f_max - f_min)
        ax.imshow(feature_map, cmap='viridis')
        ax.set_title(f'Ch {i+1}', fontsize=8)
        ax.axis('off')
    
    for i in range(num_features, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'First Conv Layer Feature Maps\nInput: {CIFAR10_CLASSES[label]}', 
                 fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"特征图可视化已保存至: {save_path}")
    plt.close()


def visualize_conv_filters(model, save_path=None):
    """
    可视化第一层卷积核的权重
    对于 3 通道输入，直接可视化 RGB 模式的滤波器
    """
    # 获取第一个卷积层的权重
    first_conv_weight = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            first_conv_weight = m.weight.data.cpu()
            break
    
    if first_conv_weight is None:
        print("未找到卷积层权重")
        return
    
    num_filters = min(first_conv_weight.size(0), 32)
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    axes = axes.flatten()
    
    for i in range(num_filters):
        ax = axes[i]
        kernel = first_conv_weight[i]  # (3, H, W)
        
        # 归一化到 [0, 1] 用于可视化
        k_min, k_max = kernel.min(), kernel.max()
        if k_max > k_min:
            kernel = (kernel - k_min) / (k_max - k_min)
        
        # 转为 (H, W, 3)
        kernel_img = kernel.permute(1, 2, 0).numpy()
        ax.imshow(kernel_img)
        ax.set_title(f'Filter {i+1}', fontsize=8)
        ax.axis('off')
    
    for i in range(num_filters, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('First Layer Convolutional Filters (Learned Features)', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"卷积核可视化已保存至: {save_path}")
    plt.close()


def main():
    set_seed(RANDOM_SEED)
    device = get_device()
    print(f"使用设备: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 加载模型
    print("\n" + "=" * 60)
    print("  实验3: 模型评估与可视化")
    print("=" * 60)
    
    model = load_model(device)
    
    # 加载测试集
    print("\n加载测试集...")
    test_transform = get_transforms(train=False)
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False,
        transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    
    # 1. 各类别准确率 + 混淆矩阵
    print("\n" + "-" * 60)
    print("1. 各类别准确率评估")
    print("-" * 60)
    class_correct, class_total, all_preds, all_labels = evaluate_per_class(
        model, test_loader, device
    )
    
    # 混淆矩阵
    try:
        cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
        plot_confusion_matrix(all_labels, all_preds, cm_path)
    except ImportError:
        print("警告: 未安装 sklearn，跳过混淆矩阵绘制")
    
    # 2. 预测结果可视化
    print("\n" + "-" * 60)
    print("2. 预测结果可视化")
    print("-" * 60)
    pred_path = os.path.join(RESULTS_DIR, 'predictions_visualization.png')
    visualize_predictions(model, test_loader, device, save_path=pred_path)
    
    # 3. 特征图可视化
    print("\n" + "-" * 60)
    print("3. 卷积特征图可视化")
    print("-" * 60)
    featmap_path = os.path.join(RESULTS_DIR, 'feature_maps.png')
    visualize_feature_maps(model, device, save_path=featmap_path)
    
    # 4. 卷积核可视化
    print("\n" + "-" * 60)
    print("4. 卷积核权重可视化")
    print("-" * 60)
    filter_path = os.path.join(RESULTS_DIR, 'conv_filters.png')
    visualize_conv_filters(model, save_path=filter_path)
    
    print("\n" + "=" * 60)
    print("  评估完成! 结果已保存至 results/ 目录")
    print("=" * 60)


if __name__ == "__main__":
    main()
