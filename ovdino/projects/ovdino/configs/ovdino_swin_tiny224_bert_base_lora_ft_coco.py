from .ovdino_swin_tiny224_bert_base_ft_coco_24ep import (
    dataloader,
    lr_multiplier,
    model,
    optimizer,
    train,
)

# =========================================================================== #
# LoRA Configuration
# =========================================================================== #
# Assuming the backbone or model supports these flags via a wrapper or internal logic
# If using PEFT, these would be passed to the PEFT config
model.backbone.lora_enabled = True
model.backbone.lora_r = 8
model.backbone.lora_alpha = 16
model.backbone.lora_dropout = 0.05
# Target modules for Swin Transformer usually include 'q', 'v' in attention blocks
# Adjust based on specific implementation
model.backbone.lora_target_modules = ["q", "v"] 

# =========================================================================== #
# Training Configuration
# =========================================================================== #
# Modify output directory to distinguish from full fine-tuning
train.output_dir = "./wkdrs/ovdino_swin_tiny224_bert_base_lora_ft_coco"

# LoRA often allows for different learning rate schedules or larger batch sizes
# due to fewer trainable parameters. Keeping base settings for now but 
# they can be overridden here.

# Example: Increase batch size if memory allows (since gradients are smaller)
# dataloader.train.total_batch_size = 32 
