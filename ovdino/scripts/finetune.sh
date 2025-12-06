#!/usr/bin/env bash
# set -x

# project config
root_dir="$(realpath $(dirname $0)/../../)"
code_dir=$root_dir/ovdino
time=$(date "+%Y%m%d-%H%M%S")

# default visible GPUs; override by exporting CUDA_VISIBLE_DEVICES before calling
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,2,7}

config_file=$1
init_ckpt=$(realpath $2)
config_name=$(basename $config_file .py)
output_dir=$root_dir/wkdrs/${config_name}_bs12
# gpu config: NUM_GPUS env or 3rd arg, defaults to 1
num_gpus=${NUM_GPUS:-${3:-1}}

# env config
export DETECTRON2_DATASETS="$root_dir/datas/"
export MODEL_ROOT="$root_dir/inits/"
export HF_HOME="$root_dir/inits/huggingface"
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

echo "Distributed Fine-Tuning with $config_name"
evaluation_dir="$output_dir/eval_coco_$time"
mkdir -p $evaluation_dir
cd $code_dir
PYTHONPATH="$(dirname $0)":$PYTHONPATH \
    python ./tools/train_net.py \
    --num-gpus $num_gpus \
    --config-file $config_file \
    --resume \
    train.init_checkpoint=$init_ckpt \
    train.output_dir=$output_dir \
    dataloader.train.total_batch_size=12 \
    dataloader.evaluator.output_dir="$evaluation_dir" | tee $output_dir/train_$time.log
    
