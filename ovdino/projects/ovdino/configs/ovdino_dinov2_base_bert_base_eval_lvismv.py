import os
import os.path as osp

from detrex.config import get_config

from .models.ovdino_dinov2_base_bert_base import model

model_root = os.getenv("MODEL_ROOT", "./inits")

dataloader = get_config("common/data/lvismv_ovd.py").dataloader
optimizer = get_config("common/optim.py").AdamW
lr_multiplier = get_config("common/coco_schedule.py").lr_multiplier_12ep
train = get_config("common/train.py").train

train.init_checkpoint = None  # dinov2 由 from_pretrained 自动加载
train.output_dir = "./wkdrs/ovdino_dinov2_base_lvismv"
train.max_iter = 90000
train.eval_period = 5000
train.log_period = 50
train.checkpointer.period = 5000
train.device = "cuda"
model.device = train.device
model.inference_template = "full"

optimizer.lr = 1e-4
optimizer.betas = (0.9, 0.999)
optimizer.weight_decay = 1e-4
optimizer.params.lr_factor_func = lambda module_name: 0.1 if "backbone" in module_name else 1

dataloader.train.num_workers = 16
dataloader.train.total_batch_size = 16
dataloader.evaluator.output_dir = train.output_dir

# 可选融合与 PEFT
model.fusion_cfg["enable"] = True
model.peft_cfg = dict(type="dora", rank=8, alpha=16.0, target_modules=["q", "k", "v", "proj"])
model.coocc_cfg = dict(enable=False)
