# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# test_tta.py
#
# 测试时自适应（TTA）推理入口。
#
# 核心思想（论文 Methods 第三节）：
#   训练好的模型在测试时面对域偏移（如不同设备/医院采集的图像），
#   性能会下降。TTA 通过在测试时对每个样本（或小批次）进行短暂的参数更新，
#   让模型"即时适应"测试域的特征分布，无需重新训练。
#
# TTA 两阶段流程（TTUL → TTPL）：
#
#   ┌─────────────────────────────────────────────────────────────┐
#   │ 输入：测试图像（batch_size 通常为 1）                         │
#   │                                                             │
#   │ Stage 1：TTUL（Test-Time Unsupervised Learning）             │
#   │   目标：更新 Adapter + Norm 参数                             │
#   │   损失：熵最小化（让模型对测试样本的预测更"确定"）               │
#   │   优化器：SGD + momentum                                    │
#   │                                                             │
#   │ Stage 2：TTPL（Test-Time Pseudo-supervised Learning）        │
#   │   目标：更新分类 Head                                        │
#   │   伪标签：用 Stage 1 更新后的模型生成二值化预测                │
#   │   加权：UAML 不确定度反向权重（高不确定度的类别权重小）          │
#   │   损失：不确定度加权 BCE                                      │
#   │                                                             │
#   │ 最终预测：Stage 2 更新后的模型推理                            │
#   │                                                             │
#   │ 重置：预测完成后，丢弃本批次的参数更新                          │
#   │       base_model 保持不变，下一个样本从相同起点开始适应         │
#   └─────────────────────────────────────────────────────────────┘
#
# 运行方式：
#   python test_tta.py --dataset ADAM --data_path ./data/ADAM \
#       --finetune ./output_dir/mured_retexpert_run1/checkpoint-best.pth \
#       --nb_classes 20 --batch_size 1 \
#       --tta_lr 0.001 --ttul_epochs 1 --ttpl_epochs 1

import argparse
import copy
import time
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import datetime
from pathlib import Path
from config import set_trainable_parameters
from models.vit_adapter import build_retexpert_vit_large
from losses.retexpert_loss import RetExpertLoss
from utils.constants import MURED_FDCM, ODIR_FDCM
import utils.misc as misc
from utils.engine import compute_metrics
from utils.datasets import build_dataset, build_ODIR_dataset, build_MESSDIOR2_dataset


def get_args_parser():
    """TTA 推理的命令行参数定义。"""
    parser = argparse.ArgumentParser('RetExpert Test-Time Adaptation (TTA)', add_help=False)

    # ---- 基础模型参数 ----
    parser.add_argument('--batch_size', default=1, type=int,
                        help='TTA 的批大小。论文建议 batch_size=1（模拟单张图像的临床场景）。'
                             '较大批次（2, 4, 8）在某些域偏移场景下效果更好（论文 Fig.9/10）')
    parser.add_argument('--input_size', default=224, type=int)
    parser.add_argument('--model', default='vit_large_patch16', type=str)
    parser.add_argument('--finetune', default='',
                        help='训练好的 checkpoint 路径（如 output_dir/.../checkpoint-best.pth）')
    parser.add_argument('--adapter_dim', default=64, type=int)
    parser.add_argument('--adapter_mode', default='AKU', type=str)

    # ---- TTA 特有参数 ----
    parser.add_argument('--tta_lr', type=float, default=1e-3,
                        help='TTA 阶段的学习率。通常比训练学习率小 10 倍以内')
    parser.add_argument('--ttul_epochs', type=int, default=1,
                        help='TTUL（无监督）阶段的迭代次数。论文建议 K=1 已足够')
    parser.add_argument('--ttpl_epochs', type=int, default=1,
                        help='TTPL（伪监督）阶段的迭代次数。论文建议 I=1 已足够')
    parser.add_argument('--adaptation_mode', default='ttul', type=str,
                        help='TTUL 阶段更新哪些参数：'
                             'ttul=Adapter+Norm（推荐）, adapter=Adapter+Proj+Head+Norm')

    # ---- 数据与环境 ----
    parser.add_argument('--data_path', default='./data/MuReD', type=str)
    parser.add_argument('--dataset', default='MuReD', type=str,
                        choices=['MuReD', 'ODIR', 'ADAM'],
                        help='测试数据集。跨域验证时使用与训练集不同的数据集（如 MuReD→ADAM）')
    parser.add_argument('--nb_classes', default=20, type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--output_dir', default='./output_dir_tta',
                        help='TTA 结果保存目录')
    parser.add_argument('--seed', default=42, type=int)

    return parser


def softmax_entropy(x):
    """
    计算 softmax 分布的信息熵（TTUL 阶段的损失函数）。

    原理：
    信息熵 H(p) = -Σ p_i × log(p_i) 衡量分布的"不确定性"。
    熵越大，分布越均匀（模型越不确定）；熵越小，分布越尖锐（模型越确定）。
    最小化熵 → 让模型对当前输入的预测更"果断"。

    注意：这里用 softmax 而非 sigmoid（多标签场景更常用 sigmoid）。
    使用 softmax 是为了将所有类别的预测视为竞争关系，
    鼓励模型选择一个"最可能"的解，而非多个不确定的解。

    Args:
        x (Tensor): 模型输出 logit，形状 (B, num_classes)

    Returns:
        Tensor: 每个样本的熵值，形状 (B,)
    """
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


class WeightedBCELoss(nn.Module):
    """
    不确定度加权的二元交叉熵损失（TTPL 阶段使用）。

    原理：
    UAML 为每个类别估计了不确定度 u_k（值越大越不确定）。
    在 TTPL 阶段，我们用伪标签（pseudo-labels）监督分类 Head，
    但不同类别的伪标签可靠性不同——不确定度低的类别更可靠。
    因此，对每个类别的 BCE 损失乘以可靠度权重 (1 - u_k)：
      - u_k 小（模型确定）→ 权重大（1 - u_k 接近 1）→ 该类别的损失贡献大
      - u_k 大（模型不确定）→ 权重小 → 该类别的损失贡献小，避免用错误伪标签更新
    """
    def forward(self, inputs, targets, weights):
        """
        Args:
            inputs (Tensor): 模型输出 logit，(B, C)
            targets (Tensor): 伪标签，(B, C)，0 或 1
            weights (Tensor): 类别可靠度权重 (1 - u_k)，(B, C)，值域 (0, 1]

        Returns:
            loss (Tensor): 加权 BCE 标量损失
        """
        # 逐元素 BCE（reduction='none' 保留每个类别的损失）
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        # (B, C)

        # 用可靠度权重加权（不确定度高的类别损失被压制）
        weighted_loss = (bce_loss * weights).mean(dim=1)  # (B,)，对类别取均值
        return weighted_loss.mean()   # 标量，对批次取均值


def run_tta_for_batch(base_model, images, args, criterion_aux):
    """
    对单个批次的图像执行完整的 TTA 流程（TTUL → TTPL → 推理）。

    关键设计：**实例级（instance-specific）自适应**
    每个批次（或样本）都从 base_model 的相同初始状态开始自适应，
    适应完成后参数被丢弃（下一个批次重新从 base_model 开始）。
    这避免了参数随时间累积漂移（catastrophic drift）。

    Args:
        base_model: 训练好的基础模型（保持不变，每次 deepcopy 一份独立副本）。
        images (Tensor): 输入图像，(B, 3, 224, 224)。
        args: 包含 tta_lr、ttul_epochs、ttpl_epochs、adaptation_mode 等。
        criterion_aux (RetExpertLoss): 辅助损失模块，用于 TTPL 的伪标签不确定度计算。

    Returns:
        final_outputs (Tensor): TTA 后的最终 logit，(B, num_classes)。
    """
    # ================================================================
    # Step 1：克隆模型（创建独立副本，不影响 base_model）
    # ================================================================
    # deepcopy：完整复制模型所有参数和状态，两个模型互相独立
    model = copy.deepcopy(base_model)
    model.eval()  # 保持 eval 模式（关闭 Dropout，BatchNorm 使用统计量）

    # ================================================================
    # Stage 1：TTUL（测试时无监督学习）
    # ================================================================
    # 目标：用熵最小化让模型适应测试域的特征分布
    # 更新：Adapter + Norm 层（不更新 Head，因为没有标签监督）

    # 设置 TTUL 阶段的可训练参数（Adapter + Projection + Norm）
    ttul_params = set_trainable_parameters(model, args.adaptation_mode)
    # SGD + momentum：在小批次/单样本上比 Adam 更稳定
    optimizer_ttul = torch.optim.SGD(ttul_params, lr=args.tta_lr, momentum=0.9)

    for _ in range(args.ttul_epochs):   # 论文建议 1 次迭代已足够
        outputs, _ = model(images)
        # 最小化熵 = 让模型对当前测试样本的预测更确定
        loss = softmax_entropy(outputs).mean()

        optimizer_ttul.zero_grad()
        loss.backward()
        optimizer_ttul.step()

    # ================================================================
    # Stage 2：TTPL（测试时伪监督学习）
    # ================================================================
    # 目标：用 Stage 1 生成的伪标签监督更新分类 Head
    # 更新：仅 Head（因为 Head 直接影响输出的疾病预测）

    # 只解冻 Head，冻结其他所有参数（包括 Stage 1 更新的 Adapter/Norm）
    ttpl_params = []
    for name, p in model.named_parameters():
        if 'head' in name:
            p.requires_grad = True
            ttpl_params.append(p)
        else:
            p.requires_grad = False

    optimizer_ttpl = torch.optim.SGD(ttpl_params, lr=args.tta_lr, momentum=0.9)
    criterion_pl = WeightedBCELoss()

    # 生成伪标签和不确定度权重（在 no_grad 下，避免计算图累积）
    with torch.no_grad():
        outputs, _ = model(images)
        probs = torch.sigmoid(outputs)   # (B, num_classes)，预测概率

        # 伪标签：用 0.5 阈值二值化当前预测概率
        # 如果 Stage 1 效果好，伪标签应比原始模型预测更准确
        pseudo_labels = (probs > 0.5).float()   # (B, num_classes)，0 或 1

        # 计算各类别不确定度 u_k（使用 UAML 的 Evidential Deep Learning 机制）
        # epoch=0, max_epochs=1：关闭 KL 退火，只看基础不确定度
        _, u_k = criterion_aux.uaml_loss(outputs, pseudo_labels, 0, 1)

        # 可靠度权重：1 - u_k（不确定度越低，权重越高）
        pl_weights = 1.0 - u_k   # (B, num_classes)

    # 用加权伪标签 BCE 更新 Head
    for _ in range(args.ttpl_epochs):   # 论文建议 1 次迭代
        outputs, _ = model(images)
        loss = criterion_pl(outputs, pseudo_labels, pl_weights)

        optimizer_ttpl.zero_grad()
        loss.backward()
        optimizer_ttpl.step()

    # ================================================================
    # 最终推理：用 TTUL+TTPL 更新后的模型生成最终预测
    # ================================================================
    with torch.no_grad():
        model.eval()
        final_outputs, _ = model(images)

    # 注意：model 是 deepcopy 的副本，此处不需要显式重置
    # base_model 始终保持原始参数，下次调用时再次 deepcopy
    return final_outputs


def main(args):
    """
    TTA 推理主函数。

    流程：
      1. 加载测试数据集（只用 test split）
      2. 加载训练好的 base_model
      3. 对每个批次执行 TTA（run_tta_for_batch）
      4. 汇总所有预测结果，计算整体评估指标
      5. 保存结果到文件
    """
    device = torch.device(args.device)
    cudnn.benchmark = True

    # ================================================================
    # Step 1：加载测试数据集
    # ================================================================
    # TTA 是测试时技术，只需要 test split（没有 val split）
    # 通过 args 传递 augmentation 参数（测试时只做确定性变换）
    # 需要为 args 添加 augmentation 相关属性（这些参数在 test_tta.py 中未定义）
    args.color_jitter = None
    args.aa = 'rand-m9-mstd0.5-inc1'
    args.reprob = 0.25
    args.remode = 'pixel'
    args.recount = 1

    if args.dataset == 'MuReD':
        dataset_test = build_dataset(is_train='test', args=args)
        fdcm_matrix = MURED_FDCM
    elif args.dataset == 'ODIR':
        dataset_test = build_ODIR_dataset(is_train='test', args=args)
        fdcm_matrix = ODIR_FDCM
    elif args.dataset == 'Messidor':
        dataset_test = build_MESSDIOR2_dataset(is_train='test', args=args)
        fdcm_matrix = None
    elif args.dataset == 'ADAM':
        # ADAM 是 TTA 的跨域验证集：模型在 MuReD 上训练，在 ADAM 上自适应推理
        dataset_test = build_dataset(is_train='test', args=args)
        fdcm_matrix = None   # ADAM 不使用 FDCM（测试时不计算 FDCM 损失）

    # TTA 通常用较小的 batch_size（论文最优为 1 或 2）
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        shuffle=False,         # 测试时不打乱，保证结果可复现
        num_workers=args.num_workers,
        drop_last=False        # 测试时不丢弃最后不满的批次
    )

    # ================================================================
    # Step 2：加载训练好的 base_model（保持不变）
    # ================================================================
    print(f"Loading base model from {args.finetune}...")
    base_model = build_retexpert_vit_large(
        num_classes=args.nb_classes,
        adapter_mode=args.adapter_mode,
        adapter_dim=args.adapter_dim
    )

    checkpoint = torch.load(args.finetune, map_location='cpu', weights_only=False)
    checkpoint_model = checkpoint.get('model', checkpoint)
    base_model.load_state_dict(checkpoint_model, strict=False)
    base_model.to(device)
    base_model.eval()   # base_model 始终保持 eval 模式（不会被直接修改）

    # RetExpertLoss 作为辅助工具，仅用于 TTPL 阶段计算不确定度 u_k
    criterion_aux = RetExpertLoss(args.nb_classes, device, fdcm_matrix=fdcm_matrix)

    # ================================================================
    # Step 3：TTA 推理循环
    # ================================================================
    print(f"Starting TTA (TTUL={args.ttul_epochs} eps, TTPL={args.ttpl_epochs} eps)...")
    start_time = time.time()

    all_probs   = []
    all_targets = []

    for i, (images, targets, _) in enumerate(data_loader_test):
        images = images.to(device, non_blocking=True)
        # targets 留在 CPU（用于最终的指标计算）

        # 对当前批次执行 TTA：deepcopy → TTUL → TTPL → 推理
        outputs = run_tta_for_batch(base_model, images, args, criterion_aux)
        # outputs: (B, num_classes) logit

        probs = torch.sigmoid(outputs)          # 转为概率
        all_probs.append(probs.cpu().numpy())   # 移回 CPU，累积结果
        all_targets.append(targets.numpy())

        if i % 10 == 0:
            print(f"Processed batch {i}/{len(data_loader_test)}")

    # ================================================================
    # Step 4：汇总并计算整体指标
    # ================================================================
    all_probs   = np.concatenate(all_probs,   axis=0)   # (N_total, num_classes)
    all_targets = np.concatenate(all_targets, axis=0)   # (N_total, num_classes)

    metrics = compute_metrics(all_probs, all_targets)
    print("\n=== TTA Evaluation Results ===")
    print(f"F1-Score: {metrics['f1']:.4f}")
    print(f"Kappa:    {metrics['kappa']:.4f}")
    print(f"AUC:      {metrics['auc']:.4f}")

    # ================================================================
    # Step 5：保存结果
    # ================================================================
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        result_path = os.path.join(args.output_dir, "tta_results.txt")
        with open(result_path, "w") as f:
            f.write(json.dumps(metrics, indent=4))
        print(f"结果已保存到：{result_path}")

    total_time = time.time() - start_time
    print(f'Total time: {str(datetime.timedelta(seconds=int(total_time)))}')


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)
