import torch.nn as nn
from detectron2.config import LazyCall as L
from detectron2.layers import ShapeSpec
from detrex.layers import PositionEmbeddingSine
from detrex.modeling.language_backbone import BERTEncoder
from detrex.modeling.matcher import HungarianMatcher
from detrex.modeling.neck import ChannelMapper
from projects.ovdino.modeling import (
    OVDINO,
    DINOCriterion,
    DINOTransformer,
    DINOTransformerDecoder,
    DINOTransformerEncoder,
    DinoV2ViTBackbone,
    HierarchicalTextFusion,
)

model = L(OVDINO)(
    backbone=L(DinoV2ViTBackbone)(
        model_name="facebook/dinov2-base",  # 使用官方 dinov2-base 预训练
        pretrained=True,
        out_indices=(6, 12, 23),  # 取多层 block 作为多尺度特征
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
            "p1": ShapeSpec(channels=384),
            "p2": ShapeSpec(channels=768),
            "p3": ShapeSpec(channels=768),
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
            num_feature_levels="${..num_feature_levels}",
            use_checkpoint=False,
        ),
        decoder=L(DINOTransformerDecoder)(
            embed_dim=256,
            num_heads=8,
            feedforward_dim=2048,
            attn_dropout=0.0,
            ffn_dropout=0.0,
            num_layers=6,
            return_intermediate=True,
            num_feature_levels="${..num_feature_levels}",
            look_forward_twice=False,
            use_checkpoint=False,
        ),
        num_feature_levels=4,
        two_stage_num_proposals=900,
        learnt_init_query=True,
    ),
    embed_dim=256,
    num_classes=1203,
    test_num_classes=1203,
    num_queries=900,
    criterion=L(DINOCriterion)(
        num_classes="${....num_classes}",
        matcher=L(HungarianMatcher)(
            cost_class=2,
            cost_bbox=5,
            cost_giou=2,
            use_focal=True,
        ),
        num_encoder_layers="${...transformer.encoder.num_layers}",
        focal_alpha=0.25,
        focal_gamma=2.0,
        two_stage_binary_cls=False,
    ),
    aux_loss=True,
    select_box_nums_for_evaluation=300,
    device="cuda",
    text_embed_dim=256,
    inference_template="full",
    fusion_cfg=dict(
        enable=False,
        module=L(HierarchicalTextFusion)(
            in_channels=256,
            text_dim=256,
            num_heads=8,
            shared=False,
        ),
    ),
    peft_cfg=dict(type="none"),
    coocc_cfg=dict(enable=False),
)
