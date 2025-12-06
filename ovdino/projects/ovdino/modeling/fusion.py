import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class HierarchicalTextFusion(nn.Module):
    """文本引导的层级融合模块：在 backbone->transformer 之间，用文本注意力+FiLM 融合多尺度视觉特征"""

    def __init__(self, in_channels: int = 256, text_dim: int = 256, num_heads: int = 8, shared: bool = False):
        super().__init__()
        self.shared = shared
        self.num_heads = num_heads
        self.query_proj = nn.ModuleList()
        self.key_proj = nn.ModuleList()
        self.value_proj = nn.ModuleList()
        self.gamma_mlp = nn.ModuleList()
        self.beta_mlp = nn.ModuleList()
        for _ in range(3):
            self.query_proj.append(nn.Conv2d(in_channels, in_channels, kernel_size=1))
            self.key_proj.append(nn.Linear(text_dim, in_channels))
            self.value_proj.append(nn.Linear(text_dim, in_channels))
            self.gamma_mlp.append(nn.Linear(text_dim, in_channels))
            self.beta_mlp.append(nn.Linear(text_dim, in_channels))
        self.out_proj = nn.ModuleList([nn.Conv2d(in_channels, in_channels, kernel_size=1) for _ in range(3)])

    def forward(self, feats, text_feat: torch.Tensor):
        """
        feats: 多尺度特征 list 或 dict，期望三个尺度
        text_feat: [B, text_dim]，通常是按类别均值后的文本全局向量
        """
        if isinstance(feats, dict):
            feats_list = [feats[k] for k in ["p1", "p2", "p3"] if k in feats]
        else:
            feats_list = feats
        out_list = []
        for idx, feat in enumerate(feats_list):
            b, c, h, w = feat.shape
            q = self.query_proj[idx](feat)
            q = q.flatten(2).transpose(1, 2)  # [B, HW, C]
            key = self.key_proj[idx](text_feat).view(b, self.num_heads, -1)
            value = self.value_proj[idx](text_feat).view(b, self.num_heads, -1)
            q = q.view(b, h * w, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
            attn = torch.einsum("bhqd,bhkd->bhqk", q, key) / (c ** 0.5)
            attn = F.softmax(attn, dim=-1)
            fused = torch.einsum("bhqk,bhkd->bhqd", attn, value)
            fused = fused.permute(0, 2, 1, 3).reshape(b, h, w, c).permute(0, 3, 1, 2)
            gamma = self.gamma_mlp[idx](text_feat).view(b, c, 1, 1)
            beta = self.beta_mlp[idx](text_feat).view(b, c, 1, 1)
            fused = self.out_proj[idx](fused + gamma * feat + beta)
            out_list.append(fused)
        return out_list
