"""
训练脚本 - Vision Transformer 图像分类实验
基于注意力机制的神经网络实验

运行方式:
    conda activate myPattern
    python train.py
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_NAME, VIT_CONFIGS, NUM_CLASSES, NUM_EPOCHS,
    LEARNING_RATE, MIN_LR, WEIGHT_DECAY, WARMUP_EPOCHS,
    LABEL_SMOOTHING, EARLY_STOP_PATIENCE, DEVICE, RANDOM_SEED,
    CHECKPOINT_DIR, RESULTS_DIR, BATCH_SIZE, NUM_WORKERS,
    AUGMENTATION, AMP_ENABLED,
)
from models.vit import create_model
from dataset import get_dataloaders, get_dataset_info, set_seed
from utils.train_utils import (
    train_one_epoch, evaluate, plot_training_curves,
    save_checkpoint, load_checkpoint, EarlyStopping, format_time,
    CosineWarmupScheduler,
)


def get_device():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train():
    set_seed(RANDOM_SEED)
    device = get_device()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  实验4: 基于注意力机制的神经网络实验")
    print("  任务: CIFAR-10 图像分类 (Vision Transformer)")
    print(f"  模型: {MODEL_NAME}")
    print(f"  开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ========== 1. 数据集 ==========
    print("\n[1/5] 准备数据集...")
    get_dataset_info()
    train_loader, val_loader, test_loader = get_dataloaders()

    # ========== 2. 模型 ==========
    print("\n[2/5] 创建模型...")
    vit_config = VIT_CONFIGS[MODEL_NAME]
    model = create_model(MODEL_NAME, num_classes=NUM_CLASSES)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型: {MODEL_NAME}")
    print(f"配置: embed_dim={vit_config['embed_dim']}, "
          f"depth={vit_config['depth']}, heads={vit_config['num_heads']}")
    print(f"参数量: {total_params/1e6:.2f}M")
    print(f"  其中 Patch Embedding + Position Encoding + Transformer "
          f"Blocks + Classification Head")

    # ========== 3. 损失函数、优化器、调度器 ==========
    print("\n[3/5] 设置训练组件...")
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_epochs=WARMUP_EPOCHS,
        total_epochs=NUM_EPOCHS, min_lr=MIN_LR, base_lr=LEARNING_RATE
    )
    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE, mode='max')

    # 自动混合精度
    scaler = torch.amp.GradScaler('cuda') if AMP_ENABLED and device.type == 'cuda' else None

    mixup_alpha = AUGMENTATION.get("mixup_alpha", None)

    print(f"损失函数: CrossEntropyLoss (label_smoothing={LABEL_SMOOTHING})")
    print(f"优化器: AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    print(f"调度器: CosineWarmup (warmup={WARMUP_EPOCHS} epochs, min_lr={MIN_LR})")
    print(f"MixUp: alpha={mixup_alpha}")
    print(f"AMP: {'启用' if scaler else '禁用'}")
    print(f"早停: patience={EARLY_STOP_PATIENCE}")

    # ========== 4. 训练 ==========
    print("\n[4/5] 开始训练...")
    print("-" * 60)

    history = {'train_loss': [], 'train_acc': [],
               'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            mixup_alpha=mixup_alpha, scaler=scaler
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start
        improved = "✓" if val_acc > best_val_acc else " "
        print(f"Epoch [{epoch:3d}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s {improved}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, scheduler, epoch,
                            best_val_acc, history, CHECKPOINT_DIR, is_best=True)

        if early_stopping(val_acc):
            print(f"\n早停触发! 在第 {epoch} epoch 停止")
            break

    total_time = time.time() - start_time
    print("-" * 60)
    print(f"训练完成! 总耗时: {format_time(total_time)}")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")

    save_checkpoint(model, optimizer, scheduler, epoch, best_val_acc,
                    history, CHECKPOINT_DIR, is_best=False)

    # ========== 5. 测试 ==========
    print("\n[5/5] 测试集评估...")
    checkpoint = load_checkpoint(model, optimizer, CHECKPOINT_DIR, 'best_model.pth')
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"测试集 - Loss: {test_loss:.4f} | Accuracy: {test_acc:.2f}%")

    # 保存结果
    curve_path = os.path.join(RESULTS_DIR, 'training_curves.png')
    plot_training_curves(history, save_path=curve_path)

    log_path = os.path.join(RESULTS_DIR, 'training_log.txt')
    with open(log_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("实验4: 基于注意力机制的神经网络实验\n")
        f.write("任务: CIFAR-10 图像分类 (Vision Transformer)\n")
        f.write(f"模型: {MODEL_NAME}\n")
        f.write(f"配置: {vit_config}\n")
        f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"参数量: {total_params/1e6:.2f}M\n")
        f.write(f"最佳验证准确率: {best_val_acc:.2f}%\n")
        f.write(f"测试准确率: {test_acc:.2f}%\n")
        f.write(f"总训练时间: {format_time(total_time)}\n")

    print(f"\n训练日志已保存至: {log_path}")
    print("\n" + "=" * 60)
    print(f"  实验完成! 测试准确率: {test_acc:.2f}%")
    print("=" * 60)

    return model, history, test_acc


if __name__ == "__main__":
    train()
