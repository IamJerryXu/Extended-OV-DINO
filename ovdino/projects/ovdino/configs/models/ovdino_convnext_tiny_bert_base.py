import torch.nn as nn
from detectron2.config import LazyCall as L
from detrex.layers import PositionEmbeddingSine
from detrex.modeling.matcher import HungarianMatcher
from detrex.modeling.neck import ChannelMapper
from projects.ovdino.modeling import (
    OVDINO,
    DINOCriterion,
    DINOTransformer,
    DINOTransformerDecoder,
    DINOTransformerEncoder,
    ConvNeXtTimmBackbone,
    HierarchicalTextFusion,
)
from detrex.modeling.language_backbone import BERTEncoder
from detectron2.layers import ShapeSpec

model = L(OVDINO)(
    backbone=L(ConvNeXtTimmBackbone)(
        model_name="convnext_tiny", 
        pretrained=True,
        out_indices=(1, 2, 3),
    ),
    language_backbone=L(BERTEncoder)(
        tokenizer_cfg=dict(tokenizer_name="bert-base-uncased"),
        model_name="bert-base-uncased",
        output_dim=256,
        padding_mode="longest",
        context_length=48,
        pooling_mode="mean",
        post_tokenize=True,
        is_normalize=False,
        is_proj=False,
        is_freeze=False,
        return_dict=False,
    ),
    position_embedding=L(PositionEmbeddingSine)(
        num_pos_feats=128,
        temperature=10000,
        normalize=True,
        offset=-0.5,
    ),
    neck=L(ChannelMapper)(
        input_shapes={
            "p1": ShapeSpec(channels=192), # convnext_tiny stage 1 (stride 8) channels
            "p2": ShapeSpec(channels=384), # convnext_tiny stage 2 (stride 16) channels
            "p3": ShapeSpec(channels=768), # convnext_tiny stage 3 (stride 32) channels
        },
        in_features=["p1", "p2", "p3"],
        out_channels=256,
        num_outs=4,
        kernel_size=1,
        norm_layer=L(nn.GroupNorm)(num_groups=32, num_channels=256),
    ),
    transformer=L(DINOTransformer)(
        encoder=L(DINOTransformerEncoder)(
            embed_dim=256,
            num_heads=8,
            feedforward_dim=2048,
            attn_dropout=0.0,
            ffn_dropout=0.0,
            num_layers=6,
            post_norm=False,
            num_feature_levels=4,
        ),
        decoder=L(DINOTransformerDecoder)(
            embed_dim=256,
            num_heads=8,
            feedforward_dim=2048,
            attn_dropout=0.0,
            ffn_dropout=0.0,
            num_layers=6,
            return_intermediate=True,
        ),
    ),
    embed_dim=256,
    num_classes=80,
    num_queries=900,
    aux_loss=True,
    criterion=L(DINOCriterion)(
        num_classes=80,
        matcher=L(HungarianMatcher)(
            cost_class=2.0,
            cost_bbox=5.0,
            cost_giou=2.0,
            cost_class_type="focal_loss_cost",
            alpha=0.25,
            gamma=2.0,
        ),
        weight_dict={
            "loss_class": 1.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
        },
        loss_class_type="focal_loss",
        alpha=0.25,
        gamma=2.0,
        two_stage_binary_cls=False,
    ),
    pixel_mean=[123.675, 116.280, 103.530],
    pixel_std=[58.395, 57.120, 57.375],
    select_box_nums_for_evaluation=300,
    fusion_module=L(HierarchicalTextFusion)(
        embed_dim=256,
        num_heads=8,
        dropout=0.0,
    ),
)
