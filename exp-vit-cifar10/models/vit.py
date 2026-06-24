"""
Vision Transformer (ViT) 模型实现
从头实现 ViT，清晰展示注意力机制的核心组件:

架构流程:
  输入图像 → Patch Embedding → + Position Encoding 
  → [Transformer Encoder × N]
    → Multi-Head Self-Attention + MLP (with residual & LayerNorm)
  → Classification Head

论文: An Image is Worth 16x16 Words (Dosovitskiy et al., 2021)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    将图像切分为固定大小的 Patches 并映射为向量序列
    
    输入:  (B, 3, H, W)
    输出:  (B, num_patches, embed_dim)
    
    例如: 32×32 图像, patch_size=4 → 64 个 patches
    每个 patch: 4×4×3=48 → 映射到 embed_dim 维度
    """

    def __init__(self, image_size=32, patch_size=4, in_channels=3, embed_dim=192):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        
        # 用卷积实现 patch embedding (等价于切分+线性映射)
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, 3, 32, 32)
        x = self.proj(x)            # (B, embed_dim, 8, 8)  [32/4=8]
        x = x.flatten(2)            # (B, embed_dim, 64)
        x = x.transpose(1, 2)       # (B, 64, embed_dim)
        return x


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制 (Multi-Head Self-Attention)
    
    Attention(Q, K, V) = softmax(Q·K^T / sqrt(d_k)) · V
    
    这是 Transformer 的核心组件，让每个 patch 能够"关注"其他所有 patches
    """

    def __init__(self, embed_dim=192, num_heads=6, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Q、K、V 的线性变换（合并为一个矩阵以提高效率）
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        
        # 输出投影
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        
        # 生成 Q、K、V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 计算注意力分数: (B, num_heads, N, N)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # 加权求和: (B, num_heads, N, head_dim)
        x = attn @ v
        
        # 合并多头: (B, N, embed_dim)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class MLP(nn.Module):
    """
    Transformer 中的前馈网络 (MLP)
    两层全连接 + GELU 激活
    """

    def __init__(self, embed_dim=192, mlp_ratio=4, dropout=0.1):
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """
    Transformer 编码器块
    结构: LayerNorm → Attention → +Residual → LayerNorm → MLP → +Residual
    """

    def __init__(self, embed_dim=192, num_heads=6, mlp_ratio=4,
                 dropout=0.1, attention_dropout=0.1):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, attention_dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_ratio, dropout)

    def forward(self, x):
        # 自注意力 + 残差连接
        x = x + self.attn(self.norm1(x))
        # MLP + 残差连接
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT)
    
    参数说明:
        image_size:  输入图像尺寸 (默认 32, CIFAR-10 大小)
        patch_size:  Patch 大小 (默认 4, 产生 64 个 patches)
        embed_dim:   嵌入维度
        depth:       Transformer 编码器层数
        num_heads:   多头注意力头数
        mlp_ratio:   MLP 隐藏层扩展比
        num_classes: 分类类别数
        dropout:     Dropout 比例
        attention_dropout: 注意力 Dropout 比例
    """

    def __init__(self, image_size=32, patch_size=4, in_channels=3,
                 embed_dim=192, depth=6, num_heads=6, mlp_ratio=4,
                 num_classes=10, dropout=0.1, attention_dropout=0.1):
        super().__init__()
        
        # Patch 嵌入层
        self.patch_embed = PatchEmbedding(
            image_size, patch_size, in_channels, embed_dim
        )
        num_patches = self.patch_embed.num_patches
        
        # 可学习的类别 token (CLS token)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # 可学习的位置编码
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(dropout)
        
        # Transformer 编码器
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim, num_heads, mlp_ratio, dropout, attention_dropout
            )
            for _ in range(depth)
        ])
        
        # 最终的 LayerNorm
        self.norm = nn.LayerNorm(embed_dim)
        
        # 分类头
        self.head = nn.Linear(embed_dim, num_classes)
        
        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        # 初始化位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # 初始化其他参数
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        B = x.shape[0]
        
        # Patch Embedding: (B, 3, 32, 32) → (B, num_patches, embed_dim)
        x = self.patch_embed(x)
        
        # 拼接 CLS token: (B, 1+num_patches, embed_dim)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 添加位置编码
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Transformer 编码器
        for block in self.blocks:
            x = block(x)
        
        # LayerNorm
        x = self.norm(x)
        
        # 取 CLS token 对应的输出进行分类
        x = self.head(x[:, 0])
        
        return x
    
    def get_attention_maps(self, x):
        """
        获取所有 Transformer 层的注意力图（用于可视化分析）
        """
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        attention_maps = []
        for block in self.blocks:
            # 提取注意力图
            normed_x = block.norm1(x)
            B, N, C = normed_x.shape
            qkv = block.attn.qkv(normed_x).reshape(
                B, N, 3, block.attn.num_heads, block.attn.head_dim
            ).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q @ k.transpose(-2, -1)) * block.attn.scale
            attn = attn.softmax(dim=-1)
            attention_maps.append(attn.detach())
            
            x = block(x)
        
        return attention_maps


def create_model(model_name="ViT-Tiny", num_classes=10, **kwargs):
    """模型工厂函数"""
    from config import VIT_CONFIGS
    
    if model_name in VIT_CONFIGS:
        config = VIT_CONFIGS[model_name].copy()
        config.update(kwargs)
        config['num_classes'] = num_classes
        return VisionTransformer(**config)
    else:
        raise ValueError(f"未知模型: {model_name}. 可选: {list(VIT_CONFIGS.keys())}")


if __name__ == "__main__":
    # 测试模型
    for name in ["ViT-Tiny", "ViT-Small", "ViT-Base"]:
        model = create_model(name, num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        y = model(x)
        params = sum(p.numel() for p in model.parameters())
        print(f"{name:<12s} input: {list(x.shape)} -> output: {list(y.shape)} | "
              f"Params: {params/1e6:.2f}M")
