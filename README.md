# CoCalib-OVDet: 共现校准的开放词汇目标检测

本项目基于 [OV-DINO](https://github.com/wanghao9610/OV-DINO) 进行扩展，旨在探索更强的开放词汇目标检测（Open-Vocabulary Object Detection）能力。我们在原版基础上增加了多种主干网络支持、LoRA 微调策略以及便捷的可视化工具。

## ✨ 主要特性 (Key Features)

1.  **多主干网络支持 (Multi-Backbone Support)**
    *   除了原有的 Swin Transformer (Tiny/Base) 和 DINOv2，新增了对 **ConvNeXt** 系列 (如 ConvNeXt-Tiny) 的支持。
    *   支持基于 `timm` 的灵活主干网络切换。

2.  **LoRA 微调 (LoRA Fine-tuning)**
    *   集成了 **LoRA (Low-Rank Adaptation)** 微调策略，允许以极低的显存占用和计算成本对大模型进行高效微调。
    *   提供了专门的 LoRA 配置文件，开箱即用。

3.  **增强的可视化工具 (Enhanced Visualization)**
    *   **Ground Truth 可视化**: 支持批量生成 COCO 格式数据集的 GT 标注图（包含 BBox、Mask 和类别标签）。
    *   **预测结果对比**: 支持生成 GT 与模型预测结果的对比拼图（Grid Layout），方便直观评估模型性能。
    *   **紧凑布局**: 自动生成紧凑对齐的 4x4 展示图，适合直接用于论文或报告。

4.  **便捷的 Demo 脚本**
    *   提供一键式 Demo 脚本，支持自定义文本提示词（Text Prompts）进行开放词汇检测测试。

## 📂 目录结构

```
OV-DINO/
├── ovdino/                 # 核心代码库 (基于 Detrex/Detectron2)
│   ├── configs/            # 配置文件
│   │   ├── common/         # 通用配置
│   │   └── models/         # 模型架构配置 (新增 ConvNeXt 等)
│   ├── projects/
│   │   └── ovdino/
│   │       ├── configs/    # 训练/测试配置 (新增 LoRA, Swin-B, ConvNeXt 配置)
│   │       └── modeling/   # 模型源码 (新增 Backbones, LoRA 适配)
│   ├── tools/              # 工具脚本
│   │   ├── train_net.py    # 训练入口
│   │   ├── visualize_coco_annotation.py # GT 可视化
│   │   ├── batch_visualize_gt.py        # 批量可视化
│   │   └── create_gt_grid.py            # 生成对比拼图
│   └── ...
├── datas/                  # 数据集目录 (COCO, LVIS 等)
├── inits/                  # 预训练权重
└── wkdrs/                  # 训练日志与模型输出
```

## 🚀 快速开始

### 1. 环境安装

请参考 [OV-DINO 官方安装指南](https://github.com/wanghao9610/OV-DINO#installation) 安装基础依赖。

此外，需要安装以下扩展依赖：
```bash
pip install timm addict
```

### 2. 数据准备

请将 COCO 数据集软链接到 `datas/coco`：
```bash
mkdir -p datas/
ln -s /path/to/coco datas/coco
```

### 3. 训练与微调

**使用 LoRA 微调 Swin-Tiny:**
```bash
cd ovdino
python tools/train_net.py --config-file projects/ovdino/configs/ovdino_swin_tiny224_bert_base_lora_ft_coco.py
```

**训练 ConvNeXt-Tiny 主干模型:**
```bash
python tools/train_net.py --config-file projects/ovdino/configs/ovdino_convnext_tiny_bert_base_ft_coco.py
```

### 4. 可视化与评估

**单张图片 Demo 测试:**
```bash
bash scripts/demo.sh 
  projects/ovdino/configs/ovdino_swin_tiny224_bert_base_infer_demo.py 
  ../wkdrs/your_model_path/model_final.pth 
  "person dog cat" 
  test.jpg 
  output.jpg
```

**生成 GT 与预测对比图:**
```bash
# 1. 批量生成 GT 可视化
python tools/batch_visualize_gt.py --coco-root ../datas/coco --outputs-dir outputs

# 2. 生成 4x4 对比拼图
python tools/create_gt_grid.py
```

## 📝 引用

如果您觉得本项目对您有帮助，请考虑引用原始 OV-DINO 论文：

```bibtex
@article{sui2024ovdino,
  title={OV-DINO: Unified Open-Vocabulary Detection with Language-Aware Selective Fusion},
  author={Sui, Hao and Wang, Hao and others},
  journal={arXiv preprint arXiv:2407.07844},
  year={2024}
}
```

## 🤝 致谢

本项目基于 [Detrex](https://github.com/IDEA-Research/detrex) 和 [Detectron2](https://github.com/facebookresearch/detectron2) 构建。感谢原作者的精彩工作。
 作业扩展版（基于官方框架，仅保留 LVIS）

本版本在官方 OV-DINO 基础上增量扩展：
- 保留原 Swin-T + BERT baseline，并新增：
  - timm 预训练 Swin-B（`swin_base_patch4_window7_224`）。
  - DINOv2 ViT 主干（`facebook/dinov2-base`），抽取多层 block 生成多尺度特征。
- 增强的文本引导层级融合模块（HierarchicalTextFusion）：视觉特征在进入 Transformer 前进行文本注意力 + FiLM 融合，可配置开关。
- PEFT：支持 LoRA / DoRA 注入 Transformer 自注意力与交叉注意力线性层。
- 轻量级 CODet 风格共现重标定：推理阶段可选的共现 prior 后处理。
- 仍使用官方 UniDI + LASF、匈牙利匹配、Focal + L1 + GIoU 等完整损失与训练/评估流程。

## 环境依赖（按照官方 README 推荐）
- 基于官方版本：Linux + CUDA 11.6 + PyTorch 1.13.1。
- 关键依赖：detectron2（仓内 `detectron2-717ab9`）、detrex、timm、transformers、open_clip_torch（可选）、lvis-api、fvcore、iopath、omegaconf、hydra-core。

### 安装流程（官方推荐）
```bash
# 0) 克隆官方仓（已在本目录中）
# git clone https://github.com/wanghao9610/OV-DINO.git
# cd OV-DINO && export root_dir=$(realpath ./) && cd $root_dir/ovdino

# 1) 设置 CUDA11.6（如非默认路径需手动 export）
export CUDA_HOME=/usr/local/cuda-11.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
nvcc -V

# 2) 创建并激活环境（官方建议）
conda create -n ovdino -y
conda activate ovdino
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia -y
conda install gcc=9 gxx=9 -c conda-forge -y   # 可选，确保编译兼容

# 3) 安装 detectron2（仓内子模块）
python -m pip install -e detectron2-717ab9

# 4) 安装本仓与 detrex
pip install -e ./detrex    # 如果 detrex 单独存在也可 -e detrex
pip install -e ./          # 安装 OV-DINO 本体
```
> 若编译失败，多半是 nvcc/gcc 版本未匹配 CUDA11.6；可保持 gcc/g++=9 或更低，并确认 nvcc 指向 11.6 版本。  
> 如需 OV-SAM（官方示例）：建议单独环境，torch2.3.1+cu121，安装 sam2，权重放入 `inits/sam2`，并再次 `python -m pip install -e detectron2-717ab9`、`pip install -e ./`。

## 数据准备（仅 LVIS）
```
Assignment_for_dl/OV-DINO/datas/lvis/
  ├── annotations/
  │     ├── lvis_v1_train.json
  │     ├── lvis_v1_val.json 或 lvis_v1_minival.json
  ├── train2017/
  └── val2017/
```
可设置环境变量：`export DETECTRON2_DATASETS=$(realpath ./datas)`。

## 预训练权重
- Swin-T/B：放在 `MODEL_ROOT`（默认 `./inits`）下的 `./swin/` 目录，例如 `swin_tiny_patch4_window7_224.pth`、`swin_base_patch4_window7_224_22kto1k.pth`。
- DINOv2：自动从 HuggingFace 下载 `facebook/dinov2-base`。
- BERT：`bert-base-uncased` 自动下载。

## 运行示例（均在 `Assignment_for_dl/OV-DINO/ovdino` 下）
### 1）Swin-T + baseline（官方原始配置）
```bash
python tools/train_net.py --num-gpus 1 \
  --config-file projects/ovdino/configs/ovdino_swin_tiny224_bert_base_eval_lvismv.py
```
> 作为基线：Swin-T + BERT + UniDI + LASF，Fusion/PEFT/共现均关闭。

### 2）Swin-B + 融合 + LoRA（新主干对比）
```bash
MODEL_ROOT=./inits \
python tools/train_net.py --num-gpus 1 \
  --config-file projects/ovdino/configs/ovdino_swin_base_bert_base_eval_lvismv.py
```
> 该配置默认打开 HierarchicalTextFusion，peft_cfg 设置为 LoRA，可在文件内调整 rank/alpha/target_modules。

### 3）DINOv2 ViT 主干（自定义 Ours-ViT）
```bash
python tools/train_net.py --num-gpus 1 \
  --config-file projects/ovdino/configs/ovdino_dinov2_base_bert_base_eval_lvismv.py
```
> 模型名 `facebook/dinov2-base`，从多个 block 抽取特征（配置中注明层号）。

### 4）仅评估已有权重
```bash
python tools/train_net.py --num-gpus 1 \
  --config-file projects/ovdino/configs/ovdino_swin_base_bert_base_eval_lvismv.py \
  --eval-only MODEL.WEIGHTS /path/to/your_model.pth
```
> 评估阶段可在配置中开启 coocc 重标定比较效果。

### 5）共现矩阵构建与推理重标定
- 离线构建矩阵：
```bash
python projects/ovdino/codet_like/build_cooccurrence_matrix.py \
  --input-json datas/lvis/annotations/lvis_v1_train.json \
  --output datas/lvis/cooccurrence/co_matrix.npy
```
- 在配置中设置 `model.coocc_cfg = dict(enable=True, matrix=torch.tensor(np.load(...)), ctx_thresh=0.5, lambda_ctx=0.2)`，推理阶段自动应用 CODet 风格重标定。

## 新增模块说明
- **Backbone 扩展**（`projects/ovdino/modeling/backbones_ext.py`）：
  - `SwinTimmBackbone`：调用 timm 的 Swin 预训练（如 `swin_base_patch4_window7_224`），输出 p1/p2/p3 多尺度特征。
  - `DinoV2ViTBackbone`：使用 `facebook/dinov2-base`，从多层 block 抽取 token 形成多尺度特征。
- **层级多模态融合**（`projects/ovdino/modeling/fusion.py`）：文本引导注意力 + FiLM，对每个尺度的视觉特征在进入 Transformer 前进行融合；通过 `fusion_cfg.enable` 控制。
- **PEFT**（`projects/ovdino/modeling/peft.py`）：提供 LoRA/DoRA 线性包装与 `apply_peft` 遍历注入，配置项 `peft_cfg` 控制类型、rank、alpha 等。
- **共现重标定**：在 `OVDINO` 推理分支中可选调用 `coocc_reweight`，根据离线共现矩阵对类别得分加 prior。

## 配置与常见调整
- 主干选择：在各配置文件的 `model.backbone` 或对应 LazyCall 中切换 `SwinTimmBackbone` / `DinoV2ViTBackbone`，并调整 `model_name`、`out_indices`、`in_features` / `ShapeSpec` 通道数。
- 融合开关：`model.fusion_cfg["enable"] = True/False`，融合模块实例在 `fusion_cfg.module`。
- PEFT：`model.peft_cfg = dict(type="none"|"lora"|"dora", rank=?, alpha=?, target_modules=[...])`。
- 共现：`model.coocc_cfg = dict(enable=True, matrix=<torch/numpy加载>, ctx_thresh=0.5, lambda_ctx=0.2)`。
- 权重：`MODEL_ROOT` 环境变量指向预训练权重目录；评估用 `MODEL.WEIGHTS` 指定完整模型权重。

## 注意
- 训练/评估流程仍沿用官方 OV-DINO（UniDI + LASF、匈牙利匹配、Focal+L1+GIoU），未使用任何 dummy 逻辑。
- 新增配置文件位于 `projects/ovdino/configs/`，可根据需要修改融合开关、PEFT 超参、共现矩阵路径等。
