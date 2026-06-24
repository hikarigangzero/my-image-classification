"""
CNN 模型定义
包含 SimpleCNN 和 ResNet18 (适配 CIFAR-10)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class SimpleCNN(nn.Module):
    """
    一个简单的卷积神经网络，用于 CIFAR-10 图像分类。
    
    结构:
    - 3 个卷积块 (Conv2d -> BatchNorm -> ReLU -> MaxPool)
    - 2 个全连接层 (带 Dropout)
    
    通过该网络可以直观观察各层特征图的变化。
    """

    def __init__(self, num_classes=10, conv_channels=(32, 64, 128),
                 fc_units=(256, 128), dropout_rate=0.3, use_batch_norm=True):
        super(SimpleCNN, self).__init__()
        
        self.conv_channels = conv_channels
        self.use_batch_norm = use_batch_norm
        
        # ---- 卷积层 ----
        layers = []
        in_channels = 3  # CIFAR-10 是 RGB 彩色图像
        
        for out_channels in conv_channels:
            layers.append(nn.Conv2d(in_channels, out_channels, 
                                     kernel_size=3, padding=1))
            if use_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # 计算卷积输出尺寸以确定全连接层输入
        # 输入: (3, 32, 32) -> 经过3次2x2 MaxPool -> (channels, 4, 4)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 32, 32)
            conv_out = self.conv_layers(dummy)
            self.conv_out_size = conv_out.view(1, -1).size(1)
        
        # ---- 全连接层 ----
        fc_layers = []
        prev_units = self.conv_out_size
        
        for units in fc_units:
            fc_layers.append(nn.Linear(prev_units, units))
            fc_layers.append(nn.ReLU(inplace=True))
            fc_layers.append(nn.Dropout(dropout_rate))
            prev_units = units
        
        fc_layers.append(nn.Linear(prev_units, num_classes))
        self.fc_layers = nn.Sequential(*fc_layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """前向传播"""
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x
    
    def get_features(self, x):
        """提取卷积特征（用于特征可视化）"""
        return self.conv_layers(x)


def get_resnet18_cifar10(num_classes=10):
    """
    获取适配 CIFAR-10 的 ResNet18 模型。
    CIFAR-10 图像为 32x32，相比 ImageNet 的 224x224 更小，
    因此修改第一层卷积和移除第一个 MaxPool。
    """
    model = resnet18(weights=None)
    # 修改第一层卷积: kernel 7->3, stride 2->1, padding 3->1
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # 移除第一个 MaxPool 层
    model.maxpool = nn.Identity()
    # 修改最后的全连接层
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def create_model(model_name="SimpleCNN", num_classes=10, **kwargs):
    """
    模型工厂函数
    
    Args:
        model_name: "SimpleCNN" 或 "ResNet18"
        num_classes: 分类类别数
        **kwargs: 传递给具体模型的额外参数
    
    Returns:
        nn.Module 模型实例
    """
    if model_name == "SimpleCNN":
        return SimpleCNN(num_classes=num_classes, **kwargs)
    elif model_name == "ResNet18":
        return get_resnet18_cifar10(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}. "
                         f"Choose from ['SimpleCNN', 'ResNet18']")


if __name__ == "__main__":
    # 测试模型
    model = create_model("SimpleCNN", num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    print(f"SimpleCNN input: {x.shape} -> output: {y.shape}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")
    
    model2 = create_model("ResNet18", num_classes=10)
    y2 = model2(x)
    print(f"\nResNet18 input: {x.shape} -> output: {y2.shape}")
    total_params2 = sum(p.numel() for p in model2.parameters())
    print(f"Total params: {total_params2:,}")
