import os
import os.path as osp

from detrex.config import get_config

from .models.ovdino_convnext_tiny_bert_base import model

model_root = os.getenv("MODEL_ROOT", "./inits")
# ConvNeXt usually downloads automatically via timm, but we can specify a path if needed.
# Here we assume timm handles it or we don't need an explicit init_checkpoint for the backbone 
# if we are fine-tuning the whole model from a COCO pretrained OV-DINO checkpoint.
# However, usually we load a full OV-DINO checkpoint.
# Let's assume we want to train from scratch or load a checkpoint that matches this architecture.
# Since this is a new architecture, we might need to train from ImageNet backbone.
# But the user asked for "ft_coco", implying fine-tuning.
# If there is no pre-trained OV-DINO with ConvNeXt, we might be training from backbone init.

# For now, let's point to a placeholder or comment it out if we expect to load from backbone.
# init_checkpoint = osp.join(model_root, "convnext_tiny_1k_224_ema.pth") 

# get default config
dataloader = get_config("common/data/coco_ovd.py").dataloader
optimizer = get_config("common/optim.py").AdamW
lr_multiplier = get_config(
    "common/coco_schedule.py"
).lr_multiplier_120k_bs32_24ep_two_steps_warmup
train = get_config("common/train.py").train

# modify training config
# train.init_checkpoint = init_checkpoint
train.output_dir = "./wkdrs/ovdino_convnext_tiny_bert_base_ft_coco"

# max training iterations
train.max_iter = 90000
train.eval_period = 5000
train.log_period = 50
train.checkpointer.period = 5000

# gradient clipping for training
train.clip_grad.enabled = True
train.clip_grad.params.max_norm = 0.1
train.clip_grad.params.norm_type = 2

# set training devices
train.device = "cuda"
model.device = train.device
model.num_classes = 80

# amp
train.amp.enabled = True

# modify optimizer config
optimizer.lr = 1e-4
optimizer.betas = (0.9, 0.999)
optimizer.weight_decay = 1e-4
optimizer.params.lr_factor_func = lambda module_name: (
    0.1 if "backbone" in module_name or "language_backbone" in module_name else 1.0
)
