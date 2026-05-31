# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# utils/lr_sched.py
#
# 学习率调度：Warmup + Cosine Annealing（余弦退火）
#
# 策略说明（论文 Methods 最后一段）：
#   AdamW 优化器，初始学习率 lr=1e-3，使用 cosine annealing with warmup：
#
#   阶段一：Warmup（预热，前 warmup_epochs=5 个 epoch）
#     lr 从 0 线性增长到目标 lr
#     作用：避免训练初期（模型随机初始化）梯度过大导致参数震荡
#
#   阶段二：Cosine Decay（余弦衰减，第 5~200 个 epoch）
#     lr 按余弦曲线从 lr 衰减到 min_lr=1e-6
#     作用：训练中后期缓慢降低学习率，使参数更精细地收敛
#
#   完整曲线示意（200 epoch，warmup=5）：
#   lr
#   1e-3 |          ___
#        |         /   \___
#        |        /        \___
#        |       /             \___
#   1e-6 |______/                 \___
#        0     5                     200 epoch
#              ↑ warmup 结束

import math


def adjust_learning_rate(optimizer, epoch, args):
    """
    按 warmup + cosine annealing 策略更新优化器的学习率。

    注意：epoch 参数是"浮点数 epoch"（data_iter_step / len(data_loader) + epoch），
    因此每个 batch 都会调用一次，实现 per-step 级别的学习率调整（而非 per-epoch）。
    这使得学习率曲线更平滑，避免每个 epoch 开始时学习率突变。

    Args:
        optimizer: PyTorch 优化器（AdamW）
        epoch (float): 当前进度（如 epoch=5.3 表示第 5 个 epoch 完成了 30%）
        args: 包含以下参数：
            - args.lr (float): 目标学习率（峰值），默认 1e-3
            - args.min_lr (float): 最小学习率（余弦衰减终点），默认 1e-6
            - args.warmup_epochs (int): 预热 epoch 数，默认 5
            - args.epochs (int): 总训练 epoch 数，默认 200

    Returns:
        lr (float): 本次更新后的学习率值
    """
    if epoch < args.warmup_epochs:
        # 预热阶段：线性从 0 增长到 args.lr
        # epoch=0 时 lr=0，epoch=warmup_epochs 时 lr=args.lr
        lr = args.lr * epoch / args.warmup_epochs
    else:
        # 余弦退火阶段：从 args.lr 衰减到 args.min_lr
        # 使用标准余弦退火公式：
        #   lr = min_lr + (lr - min_lr) × 0.5 × (1 + cos(π × progress))
        # 其中 progress = (当前 epoch - warmup_epochs) / (总 epoch - warmup_epochs)
        # progress 从 0 到 1，cos 从 cos(0)=1 到 cos(π)=-1，
        # 所以 lr 从 (min + (lr-min)×0.5×2) = lr 降到 (min + (lr-min)×0.5×0) = min
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))

    # 更新优化器中每个参数组的学习率
    # lr_scale 是层级学习率衰减（layer-wise decay）的缩放因子，
    # 若参数组未指定 lr_scale，则所有参数组使用相同的 lr
    for param_group in optimizer.param_groups:
        if "lr_scale" in param_group:
            param_group["lr"] = lr * param_group["lr_scale"]
        else:
            param_group["lr"] = lr

    return lr
