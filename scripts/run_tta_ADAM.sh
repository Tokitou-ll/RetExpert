#!/bin/bash
# 运行方式：bash scripts/run_tta_ADAM.sh（从项目根目录）
set -e
cd "$(dirname "$0")/.."
source venv/bin/activate

export CUDA_VISIBLE_DEVICES=0

DATA_PATH="./data/ADAM"
CHECKPOINT_PATH="./output_dir/mured_retexpert_run1/checkpoint-best.pth"

mkdir -p logs output_dir_tta/tta_ADAM_results

echo "Starting Test-Time Adaptation on ADAM..."

python test_tta.py \
    --dataset ADAM \
    --data_path ${DATA_PATH} \
    --nb_classes 20 \
    --model vit_large_patch16 \
    --finetune ${CHECKPOINT_PATH} \
    --input_size 224 \
    --batch_size 1 \
    --tta_lr 0.001 \
    --ttul_epochs 1 \
    --ttpl_epochs 1 \
    --adapter_mode AKU \
    --adaptation_mode adapter \
    --output_dir ./output_dir_tta/tta_ADAM_results \
    2>&1 | tee logs/tta_adam.log

echo "TTA Finished. Results:"
cat output_dir_tta/tta_ADAM_results/tta_results.txt
