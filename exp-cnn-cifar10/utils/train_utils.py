"""
训练工具函数
包含训练/验证循环、学习率调度、早停机制、日志记录等
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from datetime import datetime
from torch.optim.lr_scheduler import StepLR

from config import RESULTS_DIR, CHECKPOINT_DIR


class AverageMeter:
    """用于跟踪和计算平均值的工具类"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """
    训练一个 epoch
    
    Returns:
        loss_avg, accuracy
    """
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 统计
        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()
        
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(correct / images.size(0) * 100, images.size(0))
    
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """
    评估模型
    
    Returns:
        loss_avg, accuracy
    """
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


def plot_training_curves(history, save_path=None):
    """
    绘制训练曲线：Loss 和 Accuracy
    
    Args:
        history: 包含 'train_loss', 'val_loss', 'train_acc', 'val_acc' 的字典
        save_path: 图像保存路径
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss 曲线
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=1.5)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=1.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy 曲线
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=1.5)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=1.5)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 标记最佳准确率
    best_epoch = np.argmax(history['val_acc']) + 1
    best_acc = max(history['val_acc'])
    ax2.annotate(f'Best: {best_acc:.2f}% (Epoch {best_epoch})',
                 xy=(best_epoch, best_acc),
                 xytext=(best_epoch + 2, best_acc - 2),
                 arrowprops=dict(arrowstyle='->', color='green'),
                 fontsize=10, color='green')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存至: {save_path}")
    
    plt.close()


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, 
                    history, checkpoint_dir=CHECKPOINT_DIR, is_best=False):
    """
    保存模型检查点
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_acc': best_acc,
        'history': history,
    }
    
    # 保存最新模型
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, latest_path)
    
    # 保存最佳模型
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(checkpoint, best_path)
        print(f"  最佳模型已保存 (准确率: {best_acc:.2f}%)")


def load_checkpoint(model, optimizer=None, scheduler=None, 
                    checkpoint_dir=CHECKPOINT_DIR, filename='best_model.pth'):
    """
    加载模型检查点
    """
    path = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(path):
        print(f"检查点不存在: {path}")
        return None
    
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and checkpoint.get('optimizer_state_dict'):
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"已加载检查点: {path}")
    print(f"  Epoch: {checkpoint['epoch']}, Best Acc: {checkpoint['best_acc']:.2f}%")
    return checkpoint


class EarlyStopping:
    """早停机制：当验证集指标不再提升时停止训练"""
    
    def __init__(self, patience=10, min_delta=0, mode='max'):
        """
        Args:
            patience: 容忍多少个 epoch 没有提升
            min_delta: 最小提升阈值
            mode: 'max' 表示指标越大越好, 'min' 表示越小越好
        """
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
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return improved


def format_time(seconds):
    """格式化时间显示"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    else:
        return f"{s}s"
