"""
训练工具函数 - 包含 MixUp、余弦退火、早停等
"""

import os
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import RESULTS_DIR, CHECKPOINT_DIR


class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def mixup_data(x, y, alpha=0.2):
    """
    MixUp 数据增强
    对两个样本及其标签做线性插值
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp 损失计算"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    mixup_alpha=None, scaler=None):
    """训练一个 epoch"""
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # MixUp
        if mixup_alpha is not None and mixup_alpha > 0:
            images, labels_a, labels_b, lam = mixup_data(images, labels, mixup_alpha)

        # 自动混合精度
        if scaler is not None:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
                if mixup_alpha is not None and mixup_alpha > 0:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if mixup_alpha is not None and mixup_alpha > 0:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 准确率
        _, predicted = outputs.max(1)
        if mixup_alpha is not None and mixup_alpha > 0:
            correct = (lam * predicted.eq(labels_a).float() +
                       (1 - lam) * predicted.eq(labels_b).float()).sum().item()
        else:
            correct = predicted.eq(labels).sum().item()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(correct / images.size(0) * 100, images.size(0))

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(correct / images.size(0) * 100, images.size(0))

    return loss_meter.avg, acc_meter.avg


class CosineWarmupScheduler:
    """余弦退火 + 预热学习率调度器"""

    def __init__(self, optimizer, warmup_epochs, total_epochs,
                 min_lr=1e-5, base_lr=None):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr or optimizer.param_groups[0]['lr']
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _get_lr(self):
        if self.current_epoch <= self.warmup_epochs:
            # 线性预热
            return self.base_lr * self.current_epoch / self.warmup_epochs
        else:
            # 余弦退火
            progress = (self.current_epoch - self.warmup_epochs) / \
                       max(1, self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * \
                   (1 + math.cos(math.pi * progress))


def plot_training_curves(history, save_path=None):
    """绘制训练曲线"""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=1.5)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=1.5)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=1.5)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=1.5)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    best_epoch = np.argmax(history['val_acc']) + 1
    best_acc = max(history['val_acc'])
    ax2.annotate(f'Best: {best_acc:.2f}% (Epoch {best_epoch})',
                 xy=(best_epoch, best_acc),
                 xytext=(best_epoch + 2, best_acc - 3),
                 arrowprops=dict(arrowstyle='->', color='green'),
                 fontsize=10, color='green')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存至: {save_path}")
    plt.close()


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc,
                    history, checkpoint_dir=CHECKPOINT_DIR, is_best=False):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'history': history,
    }
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, latest_path)
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(checkpoint, best_path)
        print(f"  最佳模型已保存 (准确率: {best_acc:.2f}%)")


def load_checkpoint(model, optimizer=None,
                    checkpoint_dir=CHECKPOINT_DIR, filename='best_model.pth'):
    path = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(path):
        print(f"检查点不存在: {path}")
        return None
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"已加载检查点: {path}")
    return checkpoint


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        improved = (score > self.best_score + self.min_delta) if self.mode == 'max' \
                   else (score < self.best_score - self.min_delta)
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return improved


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0: return f"{h}h {m}m {s}s"
    elif m > 0: return f"{m}m {s}s"
    else: return f"{s}s"
