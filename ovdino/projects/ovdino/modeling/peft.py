import math
import torch
import torch.nn as nn
from typing import Iterable, Dict


class LoRALinear(nn.Module):
    """LoRA 线性层封装，适用于自注意力/交叉注意力等线性映射"""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        base_out = self.base(x)
        lora_out = (x @ self.A.t()) @ self.B.t() * self.scaling
        return base_out + lora_out


class DoRALinear(nn.Module):
    """DoRA 线性层封装，解耦方向与尺度"""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)
        self.scale = nn.Parameter(torch.ones(base.out_features, 1))

    def forward(self, x):
        w = self.base.weight
        bias = self.base.bias
        w_norm = w.norm(dim=1, keepdim=True) + 1e-6
        base_dir = torch.nn.functional.linear(x, w / w_norm, bias)
        base_out = base_dir * self.scale.view(1, -1)
        dora_out = (x @ self.A.t()) @ self.B.t() * self.scaling
        return base_out + dora_out


def _wrap_linear(module: nn.Module, target_names: Iterable[str], wrapper, rank: int, alpha: float):
    replace = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(t in name for t in target_names):
            setattr(module, name, wrapper(child, rank=rank, alpha=alpha))
            replace += 1
        else:
            replace += _wrap_linear(child, target_names, wrapper, rank, alpha)
    return replace


def apply_peft(model: nn.Module, peft_cfg: Dict):
    """遍历 Transformer，按配置注入 LoRA/DoRA，默认作用于 qkv/proj 等线性层"""
    if peft_cfg is None or peft_cfg.get("type", "none") == "none":
        return 0
    rank = peft_cfg.get("rank", 4)
    alpha = peft_cfg.get("alpha", 8.0)
    targets = peft_cfg.get("target_modules", ["q", "k", "v", "proj", "linear"])
    if peft_cfg["type"] == "lora":
        return _wrap_linear(model, targets, LoRALinear, rank, alpha)
    if peft_cfg["type"] == "dora":
        return _wrap_linear(model, targets, DoRALinear, rank, alpha)
    raise ValueError(f"未知 PEFT 类型: {peft_cfg['type']}")
