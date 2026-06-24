"""
训练脚本 - CNN 图像分类实验
基于卷积神经网络的特征学习实验

运行方式:
    source /etc/network_turbo   # 可选: 加速国外网站访问
    conda activate myPattern
    python train.py
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_NAME, CNN_CONFIG, RESNET_CONFIG,
    NUM_CLASSES, NUM_EPOCHS, LEARNING_RATE, MOMENTUM, WEIGHT_DECAY,
    LR_STEP_SIZE, LR_GAMMA, EARLY_STOP_PATIENCE, DEVICE, RANDOM_SEED,
    CHECKPOINT_DIR, RESULTS_DIR, BATCH_SIZE, NUM_WORKERS,
)
from models.cnn import create_model
from dataset import get_dataloaders, get_dataset_info, set_seed
from utils.train_utils import (
    train_one_epoch, evaluate, plot_training_curves,
    save_checkpoint, load_checkpoint, EarlyStopping, format_time,
)


def get_device():
    """获取可用设备"""
    if DEVICE == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("使用 CPU")
    return device


def train():
    """主训练函数"""
    
    # ========== 0. 设置 ==========
    set_seed(RANDOM_SEED)
    device = get_device()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("  实验3: 基于卷积神经网络的特征学习实验")
    print("  任务: CIFAR-10 图像分类")
    print(f"  模型: {MODEL_NAME}")
    print(f"  开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # ========== 1. 准备数据 ==========
    print("\n[1/5] 准备数据集...")
    get_dataset_info()
    train_loader, val_loader, test_loader = get_dataloaders()
    
    # ========== 2. 创建模型 ==========
    print("\n[2/5] 创建模型...")
    if MODEL_NAME == "SimpleCNN":
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES, **CNN_CONFIG)
    elif MODEL_NAME == "ResNet18":
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES, **RESNET_CONFIG)
    else:
        model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)
    
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型: {MODEL_NAME}")
    print(f"参数量: {total_params:,} (可训练: {trainable_params:,})")
    
    # ========== 3. 设置损失函数、优化器、学习率调度 ==========
    print("\n[3/5] 设置训练组件...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)
    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE, mode='max')
    
    print(f"损失函数: CrossEntropyLoss")
    print(f"优化器: SGD (lr={LEARNING_RATE}, momentum={MOMENTUM}, weight_decay={WEIGHT_DECAY})")
    print(f"学习率调度: StepLR (step={LR_STEP_SIZE}, gamma={LR_GAMMA})")
    print(f"早停: patience={EARLY_STOP_PATIENCE}")
    
    # ========== 4. 训练循环 ==========
    print("\n[4/5] 开始训练...")
    print("-" * 60)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'lr': []
    }
    
    best_val_acc = 0.0
    start_time = time.time()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 验证
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # 打印进度
        epoch_time = time.time() - epoch_start
        improved = "✓" if val_acc > best_val_acc else " "
        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s {improved}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_val_acc,
                history, CHECKPOINT_DIR, is_best=True
            )
        
        # 早停检查
        early_stopping(val_acc)
        if early_stopping.early_stop:
            print(f"\n早停触发! 在第 {epoch} 个 epoch 停止训练")
            break
    
    total_time = time.time() - start_time
    print("-" * 60)
    print(f"训练完成! 总耗时: {format_time(total_time)}")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    
    # 保存最新检查点
    save_checkpoint(
        model, optimizer, scheduler, epoch, best_val_acc,
        history, CHECKPOINT_DIR, is_best=False
    )
    
    # ========== 5. 测试评估 ==========
    print("\n[5/5] 测试集评估...")
    print("-" * 60)
    
    # 加载最佳模型进行测试
    checkpoint = load_checkpoint(model, optimizer, scheduler, CHECKPOINT_DIR, 'best_model.pth')
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"测试集 - Loss: {test_loss:.4f} | Accuracy: {test_acc:.2f}%")
    
    # ========== 保存结果 ==========
    # 绘制训练曲线
    curve_path = os.path.join(RESULTS_DIR, 'training_curves.png')
    plot_training_curves(history, save_path=curve_path)
    
    # 保存训练日志
    log_path = os.path.join(RESULTS_DIR, 'training_log.txt')
    with open(log_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("实验3: 基于卷积神经网络的特征学习实验\n")
        f.write("任务: CIFAR-10 图像分类\n")
        f.write(f"模型: {MODEL_NAME}\n")
        f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"参数量: {total_params:,}\n")
        f.write(f"训练轮数: {len(history['train_loss'])}\n")
        f.write(f"最佳验证准确率: {best_val_acc:.2f}%\n")
        f.write(f"测试准确率: {test_acc:.2f}%\n")
        f.write(f"总训练时间: {format_time(total_time)}\n")
        f.write(f"\n每轮结果:\n")
        f.write(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<10} "
                f"{'Val Loss':<12} {'Val Acc':<10} {'LR':<12}\n")
        for i in range(len(history['train_loss'])):
            f.write(f"{i+1:<6} {history['train_loss'][i]:<12.4f} "
                    f"{history['train_acc'][i]:<10.2f} "
                    f"{history['val_loss'][i]:<12.4f} "
                    f"{history['val_acc'][i]:<10.2f} "
                    f"{history['lr'][i]:<12.6f}\n")
    
    print(f"\n训练日志已保存至: {log_path}")
    
    print("\n" + "=" * 60)
    print("  实验完成!")
    print(f"  测试准确率: {test_acc:.2f}%")
    print("=" * 60)
    
    return model, history, test_acc


if __name__ == "__main__":
    train()
