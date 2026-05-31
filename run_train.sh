#!/bin/bash
# 运行方式：在项目根目录执行 bash run_train.sh
set -e
cd "$(dirname "$0")"
source venv/bin/activate

export CUDA_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=4

PRETRAINED_PATH="./pretrained_model/RETFound_cfp_weights.pth"
DATA_PATH="./dataset/MuReD"

mkdir -p logs output_dir/mured_retexpert_run1

# batch_size=16 x 2 GPU x accum_iter=2 = 等效 batch 64（与论文 4-GPU 一致）
# 若 OOM，改为 --batch_size 8 --accum_iter 4
torchrun \
    --nproc_per_node=2 \
    --master_port=29500 \
    train.py \
    --dataset MuReD \
    --data_path ${DATA_PATH} \
    --nb_classes 20 \
    --model vit_large_patch16 \
    --finetune ${PRETRAINED_PATH} \
    --input_size 224 \
    --batch_size 16 \
    --accum_iter 2 \
    --epochs 200 \
    --warmup_epochs 5 \
    --lr 1e-3 \
    --weight_decay 0.05 \
    --criterion RAL \
    --adapter_mode AKU \
    --tuning_mode adapter \
    --beta_UAML 0.1 \
    --gamma_FDCM 0.1 \
    --alpha_SOA 0.1 \
    --output_dir ./output_dir/mured_retexpert_run1 \
    --num_workers 8 \
    --seed 42 \
    --pin_mem 2>&1 | tee logs/train_mured.log
