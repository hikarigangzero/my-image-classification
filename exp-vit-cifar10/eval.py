"""
评估与可视化脚本 - Vision Transformer
功能:
1. 测试集评估 (整体 + 每类准确率)
2. 混淆矩阵
3. 预测结果可视化
4. ★ 注意力图可视化 (展示 Transformer 的注意力分布)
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
    MODEL_NAME, VIT_CONFIGS, NUM_CLASSES, CIFAR10_CLASSES,
    CHECKPOINT_DIR, RESULTS_DIR, DEVICE, RANDOM_SEED, BATCH_SIZE, NUM_WORKERS,
    AUGMENTATION,
)
from models.vit import create_model
from dataset import get_transforms, set_seed
import torchvision
from torch.utils.data import DataLoader


def get_device():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device):
    vit_config = VIT_CONFIGS[MODEL_NAME]
    model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)
    model = model.to(device)

    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型: {checkpoint_path}")
        print(f"  Epoch: {checkpoint['epoch']}, Best Val Acc: {checkpoint['best_acc']:.2f}%")
    else:
        print(f"警告: 未找到检查点, 使用未训练模型")

    model.eval()
    return model


def evaluate_per_class(model, test_loader, device):
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    all_preds, all_labels = [], []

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

    print("\n各类别准确率:")
    print("-" * 50)
    for i in range(NUM_CLASSES):
        acc = 100 * class_correct[i] / class_total[i]
        bar = '█' * int(acc / 5) + '░' * (20 - int(acc / 5))
        print(f"  {CIFAR10_CLASSES[i]:<12s} {bar} {acc:.2f}% "
              f"({class_correct[i]}/{class_total[i]})")
    overall = 100 * sum(class_correct) / sum(class_total)
    print("-" * 50)
    print(f"  整体准确率: {overall:.2f}%")
    return class_correct, class_total, all_preds, all_labels


def plot_confusion_matrix(all_labels, all_preds, save_path):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    ax.set(xticks=np.arange(NUM_CLASSES), yticks=np.arange(NUM_CLASSES),
           xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
           xlabel='Predicted', ylabel='True',
           title='Confusion Matrix (Normalized)')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    thresh = cm_norm.max() / 2.
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm_norm[i, j] > 0.01:
                ax.text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center',
                        color='white' if cm_norm[i, j] > thresh else 'black', fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")


def visualize_predictions(model, test_loader, device, num_samples=20, save_path=None):
    model.eval()
    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    with torch.no_grad():
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        confidences, predicted = probs.max(1)

    mean = torch.tensor(AUGMENTATION["normalize_mean"]).view(3, 1, 1)
    std = torch.tensor(AUGMENTATION["normalize_std"]).view(3, 1, 1)
    images_denorm = images.cpu() * std + mean
    images_denorm = images_denorm.clamp(0, 1)

    rows = (num_samples + 4) // 5
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
    axes = axes.flatten()
    for i in range(num_samples):
        ax = axes[i]
        ax.imshow(images_denorm[i].permute(1, 2, 0).numpy())
        true_label = CIFAR10_CLASSES[labels[i].item()]
        pred_label = CIFAR10_CLASSES[predicted[i].item()]
        correct = (predicted[i] == labels[i])
        color = 'green' if correct else 'red'
        ax.set_title(f'{"✓" if correct else "✗"} True: {true_label}\n'
                     f'Pred: {pred_label} ({confidences[i].item():.2f})',
                     color=color, fontsize=9)
        ax.axis('off')
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"预测可视化已保存至: {save_path}")
    plt.close()


def visualize_attention_maps(model, device, save_path=None):
    """
    ★ 可视化 ViT 的注意力图
    展示 Transformer 如何"关注"图像的不同区域
    """
    model.eval()

    # 获取一张测试图像
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False,
        transform=get_transforms(train=False)
    )
    idx = random.randint(0, len(test_dataset) - 1)
    image, label = test_dataset[idx]
    image_batch = image.unsqueeze(0).to(device)

    # 获取所有层的注意力图
    with torch.no_grad():
        attention_maps = model.get_attention_maps(image_batch)

    # 选择最后一层的注意力图 (CLS token 对各 patch 的注意力)
    last_attn = attention_maps[-1]  # (1, num_heads, 65, 65)
    # 取 CLS token 对所有 patch 的注意力 (去掉 CLS 自己)
    cls_attn = last_attn[0, :, 0, 1:]  # (num_heads, 64)
    num_heads = cls_attn.size(0)
    num_patches = cls_attn.size(1)
    patch_size = 4  # 32/4=8, 8*8=64 patches
    grid_size = int(np.sqrt(num_patches))

    # 反归一化原图
    mean = torch.tensor(AUGMENTATION["normalize_mean"]).view(3, 1, 1)
    std = torch.tensor(AUGMENTATION["normalize_std"]).view(3, 1, 1)
    image_np = (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    # 绘制
    rows = (num_heads + 1 + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(14, 3.5 * rows))
    axes = axes.flatten()

    # 子图 0: 原图
    axes[0].imshow(image_np)
    axes[0].set_title(f'Input: {CIFAR10_CLASSES[label]}', fontsize=10)
    axes[0].axis('off')

    # 子图 1: 平均注意力
    avg_attn = cls_attn.mean(dim=0).reshape(grid_size, grid_size).cpu().numpy()
    axes[1].imshow(avg_attn, cmap='hot', interpolation='nearest')
    axes[1].set_title('Mean Attention', fontsize=10)
    axes[1].axis('off')

    # 各头注意力图
    for h in range(min(num_heads, len(axes) - 2)):
        ax = axes[h + 2]
        attn_map = cls_attn[h].reshape(grid_size, grid_size).cpu().numpy()
        ax.imshow(attn_map, cmap='hot', interpolation='nearest')
        ax.set_title(f'Head {h + 1}', fontsize=9)
        ax.axis('off')

    for i in range(2 + num_heads, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'ViT Attention Maps (Last Layer) - CLS Token', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"注意力图已保存至: {save_path}")
    plt.close()


def main():
    set_seed(RANDOM_SEED)
    device = get_device()
    print(f"使用设备: {device}")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  实验4: 模型评估与可视化")
    print("=" * 60)
    model = load_model(device)

    test_transform = get_transforms(train=False)
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=False, transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # 1. 各类别准确率
    print("\n--- 1. 各类别准确率 ---")
    class_correct, class_total, all_preds, all_labels = evaluate_per_class(
        model, test_loader, device
    )

    # 2. 混淆矩阵
    try:
        plot_confusion_matrix(all_labels, all_preds,
                              os.path.join(RESULTS_DIR, 'confusion_matrix.png'))
    except ImportError:
        print("警告: 未安装 sklearn，跳过混淆矩阵")

    # 3. 预测可视化
    print("\n--- 2. 预测结果可视化 ---")
    visualize_predictions(model, test_loader, device,
                          save_path=os.path.join(RESULTS_DIR, 'predictions.png'))

    # 4. 注意力图可视化 (ViT 独有)
    print("\n--- 3. 注意力图可视化 ---")
    visualize_attention_maps(model, device,
                             save_path=os.path.join(RESULTS_DIR, 'attention_maps.png'))

    print("\n" + "=" * 60)
    print("  评估完成! 结果已保存至 results/ 目录")
    print("=" * 60)


if __name__ == "__main__":
    main()
