import timm
import torch
import torch.nn as nn


class SwinTimmBackbone(nn.Module):
    """基于 timm 的 Swin 主干，支持 swin_base / swin_large 等，输出多尺度特征与 detectron2 接口兼容"""

    def __init__(self, model_name: str = "swin_base_patch4_window7_224", pretrained: bool = True, out_indices=(1, 2, 3)):
        """
        model_name: timm 模型名，例如 swin_base_patch4_window7_224 / swin_large_patch4_window7_224
        out_indices: timm features_only 输出的 stage 索引，默认为 stage2/3/4
        """
        super().__init__()
        self.model_name = model_name
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        self.out_indices = out_indices
        self._out_feature_strides = {f"p{i+1}": 4 * (2 ** i) for i in range(len(out_indices))}
        chs = self.backbone.feature_info.channels()
        self._out_feature_channels = {f"p{i+1}": chs[idx] for i, idx in enumerate(out_indices)}

    def forward(self, x):
        feats = self.backbone(x)
        return {f"p{i+1}": feats[j] for i, j in enumerate(range(len(feats)))}

    def output_shape(self):
        from detectron2.layers import ShapeSpec

        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_feature_channels
        }


class DinoV2ViTBackbone(nn.Module):
    """基于 DINOv2 的 ViT 主干，使用 from_pretrained 权重，抽取中间层构造多尺度特征"""

    def __init__(self, model_name: str = "facebook/dinov2-base", pretrained: bool = True, out_indices=(6, 12, 24)):
        """
        model_name: HuggingFace 上的 dinov2 模型名，如 facebook/dinov2-base
        out_indices: 选择哪些 Transformer block 的输出作为多尺度特征（层号从 0 开始）
        """
        super().__init__()
        from transformers import AutoImageProcessor, Dinov2Model

        self.model_name = model_name
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Dinov2Model.from_pretrained(model_name) if pretrained else Dinov2Model.from_config(
            Dinov2Model.config_class()
        )
        self.out_indices = out_indices
        hidden_size = self.model.config.hidden_size
        self.proj3 = nn.Conv2d(hidden_size, hidden_size // 2, kernel_size=1)
        self.proj4 = nn.Conv2d(hidden_size, hidden_size, kernel_size=1)
        self.proj5 = nn.Conv2d(hidden_size, hidden_size, kernel_size=1)
        self._out_feature_channels = {"p1": hidden_size // 2, "p2": hidden_size, "p3": hidden_size}
        self._out_feature_strides = {"p1": 16, "p2": 32, "p3": 64}

    def forward(self, x):
        """前向时将输入送入 dinov2，抽取中间层 token，再 reshape 为多尺度 feature map"""
        # dinov2 采用 14x14 patch，假设输入已按官方预处理缩放
        outputs = self.model(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        feats = []
        for idx in self.out_indices:
            tokens = hidden_states[idx]  # [B, seq, C]
            b, s, c = tokens.shape
            h = w = int((s - 1) ** 0.5)  # 去掉 cls token
            patch_tokens = tokens[:, 1:, :].transpose(1, 2).reshape(b, c, h, w)
            feats.append(patch_tokens)
        f3 = self.proj3(feats[0])
        f4 = self.proj4(feats[1])
        f5 = self.proj5(feats[2])
        return {"p1": f3, "p2": f4, "p3": f5}

    def output_shape(self):
        from detectron2.layers import ShapeSpec

        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_feature_channels
        }


class ConvNeXtTimmBackbone(nn.Module):
    """基于 timm 的 ConvNeXt 主干"""

    def __init__(self, model_name: str = "convnext_tiny", pretrained: bool = True, out_indices=(1, 2, 3)):
        super().__init__()
        self.model_name = model_name
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        self.out_indices = out_indices
        
        # Get channels and strides from timm feature_info
        feature_info = self.backbone.feature_info
        # timm feature_info.reduction() returns the stride for each stage
        self._out_feature_channels = {f"p{i+1}": feature_info.channels()[idx] for i, idx in enumerate(out_indices)}
        self._out_feature_strides = {f"p{i+1}": feature_info.reduction()[idx] for i, idx in enumerate(out_indices)}

    def forward(self, x):
        feats = self.backbone(x)
        return {f"p{i+1}": feats[j] for i, j in enumerate(range(len(feats)))}

    def output_shape(self):
        from detectron2.layers import ShapeSpec

        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_feature_channels
        }
