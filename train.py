# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# train.py
#
# 训练入口文件，负责：
#   1. 解析命令行参数
#   2. 初始化分布式训练环境
#   3. 构建数据集、模型、损失函数、优化器
#   4. 执行训练循环（含验证和模型保存）
#
# 运行方式（单卡）：
#   python train.py --dataset MuReD --data_path ./dataset/MuReD ...
#
# 运行方式（双卡分布式，推荐）：
#   torchrun --nproc_per_node=2 train.py --dataset MuReD ...
#
# 或使用封装好的脚本：
#   bash run_train.sh

import argparse
import os
import time
import datetime
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from pathlib import Path

from models.vit_adapter import build_retexpert_vit_large
from losses.retexpert_loss import RetExpertLoss
from config import get_dataset_config, set_trainable_parameters
from utils.engine import train_one_epoch, evaluate
from utils.constants import MURED_FDCM, ODIR_FDCM
import utils.misc as misc
from utils.datasets import build_dataset, build_ODIR_dataset
from losses import Ralloss


def get_args_parser():
    """
    定义所有命令行参数。

    参数分为六组：
      1. 基础参数：批大小、训练轮次、梯度累积
      2. 模型参数：ViT 配置、Adapter 配置
      3. 优化器参数：学习率、权重衰减、调度策略
      4. 损失函数参数：主损失类型、辅助损失权重
      5. 数据与环境参数：数据集路径、GPU 配置
      6. 数据增强参数：AutoAugment、RandomErasing 等
    """
    parser = argparse.ArgumentParser('RetExpert Training', add_help=False)

    # ---- 基础参数 ----
    parser.add_argument('--batch_size', default=16, type=int,
                        help='每个 GPU 的批大小。等效批大小 = batch_size × GPU数 × accum_iter')
    parser.add_argument('--epochs', default=50, type=int,
                        help='总训练轮次。论文使用 200 epoch')
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='梯度累积步数。accum_iter=2 时等效批大小翻倍，但显存不增加。'
                             '论文用 batch=16, GPU=2, accum=2，等效 batch=64')

    # ---- 模型参数 ----
    parser.add_argument('--model', default='vit_large_patch16', type=str,
                        help='模型名称（目前仅支持 vit_large_patch16）')
    parser.add_argument('--input_size', default=224, type=int,
                        help='输入图像尺寸。ViT-Large 标准输入为 224×224')
    parser.add_argument('--drop_path', type=float, default=0.2,
                        help='Stochastic Depth 的 drop rate（当前代码未使用，保留接口）')
    parser.add_argument('--finetune', default='',
                        help='预训练权重路径（如 RETFound_cfp_weights.pth）。'
                             '留空则随机初始化（不推荐）')
    parser.add_argument('--adapter_dim', default=64, type=int,
                        help='AKU Adapter 的瓶颈维度。64 是 1024 的 1/16，'
                             '减小可降低参数量但可能影响性能')
    parser.add_argument('--tuning_mode', default='adapter', type=str,
                        help='微调策略：'
                             'adapter=Adapter+Head+Norm（推荐）, '
                             'head=仅分类头, '
                             'full=全量微调, '
                             'ttul=TTA无监督阶段')

    # ---- RetExpert 特有参数 ----
    parser.add_argument('--adapter_mode', default='AKU', type=str,
                        choices=['AKU', 'AKU_att'],
                        help='Adapter 插入位置：'
                             'AKU=Attention前+MLP前（默认，效果更好）, '
                             'AKU_att=仅Attention前')

    # ---- 优化器与学习率调度 ----
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='峰值学习率（warmup 结束时达到）。论文使用 1e-3')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='AdamW 的权重衰减系数。论文使用 0.05')
    parser.add_argument('--layer_decay', type=float, default=0.65,
                        help='层级学习率衰减系数（当前代码未完全实现，保留接口）')
    parser.add_argument('--min_lr', type=float, default=1e-6,
                        help='余弦退火的最小学习率（训练末期）')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='学习率线性预热的 epoch 数。预热结束后开始余弦衰减')

    # ---- 损失函数参数 ----
    parser.add_argument('--criterion', default='RAL', type=str,
                        choices=['RAL', 'BCE'],
                        help='主分类损失类型：'
                             'RAL=Rank-Adaptive Loss（推荐，适合长尾分布）, '
                             'BCE=标准二元交叉熵')
    parser.add_argument('--beta_UAML', type=float, default=0.1,
                        help='UAML 损失的权重 β。论文默认 0.1')
    parser.add_argument('--gamma_FDCM', type=float, default=0.1,
                        help='FDCM 损失的权重 γ。论文默认 0.1')
    parser.add_argument('--alpha_SOA', type=float, default=0.1,
                        help='SOA/KLD 损失的权重 α。论文默认 0.1')

    # ---- 数据与运行环境 ----
    parser.add_argument('--data_path', default='./dataset/MuReD', type=str,
                        help='数据集根目录路径')
    parser.add_argument('--dataset', default='MuReD', type=str,
                        choices=['MuReD', 'ODIR'],
                        help='使用的数据集名称')
    parser.add_argument('--nb_classes', default=20, type=int,
                        help='类别数（会被 config 自动覆盖，无需手动设置）')
    parser.add_argument('--output_dir', default='./output_dir',
                        help='模型 checkpoint 和日志的保存目录')
    parser.add_argument('--device', default='cuda',
                        help='训练设备。有 GPU 时用 cuda，否则用 cpu（极慢）')
    parser.add_argument('--seed', default=42, type=int,
                        help='随机种子，保证实验可复现。论文用 5 个种子取均值')
    parser.add_argument('--num_workers', default=8, type=int,
                        help='DataLoader 的并行工作进程数。建议 = CPU核数/GPU数')
    parser.add_argument('--pin_mem', action='store_true',
                        help='开启内存锁页（pin memory），加速 CPU→GPU 数据传输')
    parser.add_argument('--dist_url', default='env://',
                        help='分布式训练的通信地址（torchrun 时自动设置）')
    parser.add_argument('--local-rank', type=int, default=0,
                        help='当前进程的本地 GPU 编号（torchrun 自动设置）')
    parser.add_argument('--dist_on_itp', action='store_true',
                        help='是否在 ITP（微软内部训练平台）上运行分布式训练')
    parser.add_argument('--task', default='', type=str,
                        help='任务前缀（供 checkpoint 命名使用，通常留空）')

    # ---- 数据增强参数（供 utils/datasets.py 的 build_transform 使用）----
    parser.add_argument('--color_jitter', type=float, default=None,
                        help='颜色抖动强度（亮度/对比度/饱和度）。None 表示不使用')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1',
                        help='AutoAugment 策略字符串（timm 格式）')
    parser.add_argument('--reprob', type=float, default=0.25,
                        help='RandomErasing 概率（随机擦除图像部分区域）')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='RandomErasing 填充模式：pixel=随机像素, const=固定值')
    parser.add_argument('--recount', type=int, default=1,
                        help='RandomErasing 的擦除区域数量')

    return parser


def main(args):
    """
    训练主函数，按以下顺序执行：
      Step 1：初始化分布式环境
      Step 2：设置随机种子
      Step 3：构建数据集和 DataLoader
      Step 4：构建模型并加载预训练权重
      Step 5：设置可训练参数（冻结主干）
      Step 6：构建损失函数
      Step 7：构建优化器
      Step 8：训练循环（含验证和 checkpoint 保存）
    """

    # =========================================================================
    # Step 1：从 config.py 读取数据集元信息，初始化分布式训练
    # =========================================================================
    ds_config = get_dataset_config(args.dataset)
    args.nb_classes = ds_config['num_classes']  # 自动从 config 获取类别数
    print(f"Loaded config for {args.dataset}: {args.nb_classes} classes.")

    # 初始化分布式训练（torchrun 启动时自动配置环境变量）
    # 单卡时 args.distributed=False，多卡时 args.distributed=True
    misc.init_distributed_mode(args)
    device = torch.device(args.device)

    # =========================================================================
    # Step 2：设置随机种子（确保实验可复现）
    # =========================================================================
    # 不同 rank 的进程使用不同种子（seed + rank），避免各 GPU 加载相同的数据顺序
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    # cudnn.benchmark=True：让 cuDNN 自动选择最优卷积算法（对固定输入尺寸有加速效果）
    cudnn.benchmark = True

    # =========================================================================
    # Step 3：构建数据集和 DataLoader
    # =========================================================================
    if args.dataset == 'MuReD':
        dataset_train = build_dataset(is_train='train', args=args)
        dataset_val   = build_dataset(is_train='val',   args=args)
        dataset_test  = build_dataset(is_train='test',  args=args)
        fdcm_matrix = MURED_FDCM  # 20×20 共现矩阵，用于 FDCM 损失
    elif args.dataset == 'ODIR':
        dataset_train = build_ODIR_dataset(is_train='train', args=args)
        dataset_val   = build_ODIR_dataset(is_train='val',   args=args)
        dataset_test  = build_ODIR_dataset(is_train='test',  args=args)
        fdcm_matrix = ODIR_FDCM   # 8×8 共现矩阵
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not supported")

    # 分布式 Sampler：确保每个 GPU 看到不同的数据子集（不重叠、不遗漏）
    num_tasks   = misc.get_world_size()  # 总 GPU 数（单卡为 1）
    global_rank = misc.get_rank()        # 当前进程的 rank（单卡为 0）

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train,
        num_replicas=num_tasks,
        rank=global_rank,
        shuffle=True    # 训练集每 epoch 打乱顺序
    )
    # 验证集和测试集使用顺序采样（不打乱，保证评估结果稳定）
    sampler_val  = torch.utils.data.SequentialSampler(dataset_val)
    sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,   # 丢弃最后不满一个 batch 的数据（保证 DDP 各进程 batch 数相同）
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False   # 验证集不丢弃（需要评估全部样本）
    )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    # =========================================================================
    # Step 4：构建模型并加载预训练权重（RETFound）
    # =========================================================================
    print(f"Creating model: {args.model}")
    model = build_retexpert_vit_large(
        num_classes=args.nb_classes,
        adapter_mode=args.adapter_mode,
        adapter_dim=args.adapter_dim
    )

    if args.finetune:
        # 加载预训练权重（支持两种格式：
        #   1. {'model': state_dict, ...}（MAE/RetFound 标准格式）
        #   2. 直接是 state_dict（部分 HuggingFace 上传的格式）
        checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)
        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint_model = checkpoint.get('model', checkpoint)

        # 过滤形状不匹配的参数（主要是分类头）
        # RETFound 的 head 是 ImageNet 1000 类，我们的 head 是 20 类（MuReD），形状不同
        # 删除不匹配的 key，让这些参数保持随机初始化
        state_dict = model.state_dict()
        for k in list(checkpoint_model.keys()):
            if k in state_dict and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint (shape mismatch)")
                del checkpoint_model[k]

        # strict=False：允许缺少 key（新增的 Adapter 参数）或多余的 key（删除的 head）
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
        # 正常情况下：
        #   missing_keys = Adapter 参数 + 新 head（242 个，正常）
        #   unexpected_keys = []（无多余参数）

    model.to(device)

    # DDP（分布式数据并行）包装
    # model_without_ddp 保存对原始模型的引用，用于访问参数名（DDP 会加 'module.' 前缀）
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            find_unused_parameters=True  # 冻结层的梯度为 None，需要此选项避免 DDP 报错
        )
        model_without_ddp = model.module

    # =========================================================================
    # Step 5：设置可训练参数（冻结 RETFound 主干，解冻 Adapter+Head+Norm）
    # =========================================================================
    _ = set_trainable_parameters(model_without_ddp, args.tuning_mode)

    # 统计并打印可训练参数量
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Number of trainable params: {n_parameters / 1e6:.2f}M')
    # 预期输出：约 6.47M（论文报告 6.45M）

    # =========================================================================
    # Step 6：构建损失函数
    # =========================================================================
    # (A) 主分类损失：RAL 或 BCE
    if args.criterion == 'RAL':
        # RAL（Rank-Adaptive Loss）：专为长尾多标签设计
        # gamma_neg=2：负样本聚焦（论文比默认的 4 更温和，平衡稀有类学习）
        # gamma_pos=0：正样本不做聚焦衰减（不放弃难正样本）
        # clip=0.05：概率偏移（减少简单负样本的梯度）
        # lamb=1.5：排名自适应参数
        criterion_cls = Ralloss(
            gamma_neg=2, gamma_pos=0,
            clip=0.05, eps=1e-8,
            lamb=1.5, epsilon_neg=0.0, epsilon_pos=1.0
        )
    else:
        # 标准 BCE（基线对比用）
        criterion_cls = torch.nn.BCEWithLogitsLoss()

    # (B) 辅助损失：UAML + FDCM + SOA（三合一）
    criterion_aux = RetExpertLoss(
        num_classes=args.nb_classes,
        device=device,
        fdcm_matrix=fdcm_matrix,  # 传入对应数据集的共现矩阵
        alpha_kl=3.0              # SOA 的温度系数（论文默认）
    )

    # =========================================================================
    # Step 7：构建优化器（AdamW）
    # =========================================================================
    # 只优化 requires_grad=True 的参数（约 6.47M）
    params_to_optimize = [p for p in model_without_ddp.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=args.lr,              # 峰值学习率 1e-3（warmup 后达到）
        weight_decay=args.weight_decay  # L2 正则化 0.05
    )
    # NativeScalerWithGradNormCount：混合精度（AMP）梯度缩放器
    # 在 fp16 计算时防止梯度下溢，同时统计梯度范数
    loss_scaler = misc.NativeScalerWithGradNormCount()

    # =========================================================================
    # Step 8：训练循环
    # =========================================================================
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_f1 = 0.0  # 记录历史最佳 val F1，用于决定是否保存 checkpoint

    for epoch in range(args.epochs):

        # 分布式训练：每 epoch 更新采样器的随机种子
        # 保证不同 epoch 的数据顺序不同（避免模型过拟合特定数据顺序）
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        # ---- 训练一个 epoch ----
        # 返回 train_stats：{'lr': ..., 'loss': ...}
        train_stats = train_one_epoch(
            model, criterion_cls, criterion_aux,
            data_loader_train, optimizer, device, epoch,
            loss_scaler, args=args
        )

        # ---- 每 5 个 epoch 或最后一个 epoch 做验证 ----
        # 频繁验证会减慢训练速度，每 5 epoch 是效率与监控频率的平衡
        if (epoch % 5 == 0) or (epoch + 1 == args.epochs):
            val_stats = evaluate(data_loader_val, model, device, args=args)
            print(f"Epoch {epoch} Val: F1={val_stats['f1']:.4f} Kappa={val_stats['kappa']:.4f}")

            # 保存最优模型（以 val F1 为标准）
            # checkpoint 只在 F1 提升时保存，避免磁盘空间浪费
            if val_stats["f1"] > max_f1:
                max_f1 = val_stats["f1"]
                if args.output_dir:
                    misc.save_model(
                        args=args, model=model,
                        model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler,
                        epoch=epoch
                    )
                    print(f"  → 新最优 F1={max_f1:.4f}，已保存 checkpoint")

        # ---- 记录日志到 log.txt ----
        # 每 epoch 写一行 JSON，包含训练指标（和验证指标，如果本 epoch 做了评估）
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}
        if (epoch % 5 == 0) or (epoch + 1 == args.epochs):
            # 验证 epoch：追加 val_xxx 指标（F1、Kappa、AUC 等）
            log_stats.update({f'val_{k}': v for k, v in val_stats.items()})
        if args.output_dir and misc.is_main_process():
            # 只在主进程（rank 0）写日志，避免多进程写入冲突
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    # 创建输出目录（parents=True 支持多级目录，exist_ok=True 避免已存在时报错）
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
