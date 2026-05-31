# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# utils/engine.py
#
# 本文件实现训练和评估的核心引擎：
#   - compute_metrics：计算多标签分类的综合评估指标
#   - train_one_epoch：单 epoch 训练循环（含 AMP 混合精度、梯度累积、SOA 策略）
#   - evaluate：验证/测试集推理与指标计算

import math
import sys
import random
import torch
import numpy as np
from typing import Iterable, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score, average_precision_score, hamming_loss
)
import utils.misc as misc
import utils.lr_sched as lr_sched


def compute_metrics(probs, targets, threshold=0.5, average='samples'):
    """
    计算多标签分类任务的综合评估指标。

    指标说明：
    ┌────────────┬──────────────────────────────────────────────────────┐
    │ 指标        │ 说明                                                  │
    ├────────────┼──────────────────────────────────────────────────────┤
    │ F1-Score   │ 精确率和召回率的调和均值，主要监控指标                   │
    │            │ average='samples'：先对每个样本计算 F1，再取均值         │
    │            │ 适合多标签场景，对每个患者的诊断正确率敏感               │
    ├────────────┼──────────────────────────────────────────────────────┤
    │ Kappa      │ Cohen's Kappa：衡量预测与随机猜测的差距                 │
    │            │ 值域 [-1, 1]，0 表示随机猜测，1 表示完美预测            │
    │            │ 这里对展平的标签矩阵计算，反映整体一致性                 │
    ├────────────┼──────────────────────────────────────────────────────┤
    │ AUC        │ ROC 曲线下面积，与阈值无关，反映排序能力                │
    │            │ 0.5=随机，1.0=完美。样本数极少时可能计算失败            │
    ├────────────┼──────────────────────────────────────────────────────┤
    │ AUPR       │ Precision-Recall 曲线下面积，对长尾分布更敏感           │
    │            │ 稀有疾病的预测质量在 AUPR 上体现更明显                  │
    ├────────────┼──────────────────────────────────────────────────────┤
    │ Hamming    │ Hamming Loss：标签错误率 = 预测错误的类别数/总类别数     │
    │            │ 值越小越好（0=完美，1=全错）                             │
    └────────────┴──────────────────────────────────────────────────────┘

    为什么用 average='samples'（而非 'macro' 或 'micro'）：
    - 'samples'：每个患者计算一次 F1，再平均。关注每个患者的整体诊断准确度。
    - 'macro'：每个疾病类别计算一次 F1，再平均。稀有类别权重与多数类相同。
    - 'micro'：将所有类别的 TP/FP/FN 累加后计算。被多数类主导。
    论文使用 'samples' 是为了反映临床视角（每个患者的诊断质量）。

    Args:
        probs (np.ndarray): 预测概率矩阵，形状 (N, C)，值域 [0, 1]。
        targets (np.ndarray): 真实标签矩阵，形状 (N, C)，值为 0 或 1。
        threshold (float): 二值化阈值，默认 0.5。
                           训练初期模型不确定，阈值 0.3~0.4 可能更合适（实验用）。
        average (str): sklearn 多标签平均策略，默认 'samples'。

    Returns:
        dict: 包含所有指标的字典：
              {'acc', 'precision', 'recall', 'f1', 'auc', 'aupr', 'kappa', 'hamming'}
    """
    # 将概率转化为二值预测（>=threshold 视为阳性）
    preds = (probs >= threshold).astype(int)   # (N, C)，0 或 1
    targets = targets.astype(int)

    acc       = accuracy_score(targets, preds)
    precision = precision_score(targets, preds, average=average, zero_division=0)
    recall    = recall_score(targets, preds, average=average, zero_division=0)
    f1        = f1_score(targets, preds, average=average, zero_division=0)

    # AUC 和 AUPR 使用原始概率（连续值），不需要阈值
    # 当某个类别在当前批次中只有一种标签值（全 0 或全 1）时，sklearn 会抛出 ValueError
    try:
        auc = roc_auc_score(targets, probs, average=average)
    except ValueError:
        auc = 0.0   # 罕见类别在小批次中可能全为负样本，此时 AUC 无意义

    try:
        aupr = average_precision_score(targets, probs, average=average)
    except ValueError:
        aupr = 0.0

    # Kappa：对展平的标签矩阵计算（将 N×C 矩阵展平为 N*C 长度的向量）
    # 这是多标签 Kappa 的近似计算方式
    kappa   = cohen_kappa_score(targets.flatten(), preds.flatten())
    hamming = hamming_loss(targets, preds)

    return {
        "acc":       acc,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "auc":       auc,
        "aupr":      aupr,
        "kappa":     kappa,
        "hamming":   hamming
    }


def train_one_epoch(model: torch.nn.Module,
                    criterion_cls: torch.nn.Module,
                    criterion_aux: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    max_norm: float = 0,
                    mixup_fn: Optional[object] = None,
                    log_writer=None,
                    args=None):
    """
    执行一个完整的训练 epoch。

    核心流程（每个 batch）：
      1. 调整学习率（per-step cosine annealing）
      2. 前向传播：得到最终 logit 和各 Block 的中间 logit（用于 SOA）
      3. 随机选一个中间 Block 的输出（SOA 策略）
      4. 计算主分类损失（RAL 或 BCE）
      5. 计算辅助损失（UAML + FDCM + SOA）
      6. 聚合总损失：L = L_cls + β·L_UAML + γ·L_FDCM + α·L_SOA
      7. AMP 混合精度反向传播
      8. 梯度累积达到 accum_iter 时更新参数

    关键技术：
    - AMP（自动混合精度）：用 fp16 计算前向传播（节省显存、加速），
      梯度缩放（loss_scaler）防止 fp16 梯度下溢
    - 梯度累积（accum_iter）：模拟更大的批大小，
      accum_iter=2 时等效批大小 × 2，显存需求不变
    - per-step 学习率调整：比 per-epoch 更平滑，避免学习率突变

    Args:
        model: RetExpertViT 模型（可能被 DDP 包装）。
        criterion_cls: 主分类损失（Ralloss 或 BCEWithLogitsLoss）。
        criterion_aux: 辅助损失（RetExpertLoss，包含 UAML/FDCM/SOA）。
        data_loader: 训练集 DataLoader。
        optimizer: AdamW 优化器。
        device: 计算设备（cuda）。
        epoch (int): 当前 epoch 编号（用于学习率计算和 UAML 退火）。
        loss_scaler: AMP 梯度缩放器（NativeScalerWithGradNormCount）。
        max_norm (float): 梯度裁剪的最大范数，0 表示不裁剪。
        mixup_fn: Mixup 数据增强函数（当前未使用，保留接口）。
        log_writer: TensorBoard 写入器（None 时不写 TensorBoard）。
        args: 命令行参数，需要 args.accum_iter、args.beta_UAML 等。

    Returns:
        dict: 本 epoch 的平均统计量，如 {'lr': ..., 'loss': ...}
    """
    model.train(True)   # 开启训练模式（启用 Dropout 和 BatchNorm 的训练行为）

    # MetricLogger：追踪并平滑显示训练指标
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20   # 每 20 个 batch 打印一次进度
    accum_iter = args.accum_iter

    optimizer.zero_grad()  # 清零梯度（放在循环外，为梯度累积做准备）

    for data_iter_step, (samples, targets, _) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):

        # ---- 每 accum_iter 步更新一次学习率（per-step 调度）----
        # 浮点 epoch = data_iter_step / len(data_loader) + epoch
        # 例如 epoch=5，第 30/176 步 → 浮点 epoch ≈ 5.17
        # 这使学习率在一个 epoch 内平滑变化（而非每 epoch 跳变）
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer,
                data_iter_step / len(data_loader) + epoch,
                args
            )

        # 将数据移到 GPU（non_blocking=True：异步传输，与 CPU 计算重叠）
        samples = samples.to(device, non_blocking=True)   # (B, 3, 224, 224)
        targets = targets.to(device, non_blocking=True)   # (B, num_classes)

        # Mixup 数据增强（当前实验未启用，保留接口）
        # Mixup：将两个样本线性插值，标签也相应混合，提升泛化能力
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        # ---- AMP 混合精度前向传播 ----
        # autocast 上下文中：矩阵乘法等计算自动用 fp16，保持精度关键操作用 fp32
        with torch.amp.autocast('cuda'):

            # 前向传播：outputs 是最终 logit，outputlist 是各 Block 的中间 logit
            outputs, outputlist = model(samples)
            # outputs: (B, num_classes=20)
            # outputlist: 24 个元素的列表，每个 (B, num_classes=20)

            # ---- SOA 策略（随机单热激活）----
            # 从 24 个中间 Block 输出中随机选一个（论文 Eq.1）
            # 选取范围：0 到 23（包含最后一个 Block 的前一层），
            # 让被选中的 Block 输出接近最终输出，增强所有 Block 的泛化能力
            block_num = random.randint(0, len(outputlist) - 1)
            outputs_rb = outputlist[block_num]   # (B, num_classes)

            # ---- 计算主分类损失 ----
            loss_cls = criterion_cls(outputs, targets)
            # RAL 返回 -loss.sum()（所有 batch 和类别求和，未做均值）

            # ---- 计算辅助损失（UAML + FDCM + SOA）----
            loss_uaml, loss_fdcm, loss_soa, _ = criterion_aux(
                outputs, targets, epoch, args.epochs, outputs_rb
            )
            # _ 是 u_k（不确定度），训练时不直接使用，TTA 时使用

            # ---- 聚合总损失 ----
            # L_total = L_cls + β·L_UAML + γ·L_FDCM + α·L_SOA
            # 论文默认：β=γ=α=0.1
            loss = (loss_cls
                    + args.beta_UAML  * loss_uaml
                    + args.gamma_FDCM * loss_fdcm
                    + args.alpha_SOA  * loss_soa)

        loss_value = loss.item()  # 转为 Python 标量，用于日志

        # 数值检查：如果 loss 变为 NaN 或 Inf，通常是学习率过大或数据问题，直接停止
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        # ---- 梯度累积 ----
        # 将 loss 除以 accum_iter，使累积梯度等效于一个大 batch 的平均梯度
        loss /= accum_iter
        # loss_scaler 调用：
        #   1. fp16 反向传播（自动将 fp16 梯度缩放回 fp32）
        #   2. 梯度裁剪（max_norm=0 时跳过）
        #   3. 当 update_grad=True 时，调用 optimizer.step() 更新参数
        loss_scaler(
            loss, optimizer,
            clip_grad=max_norm,
            parameters=model.parameters(),
            create_graph=False,
            update_grad=(data_iter_step + 1) % accum_iter == 0  # 每 accum_iter 步更新一次
        )

        # 每 accum_iter 步清零梯度，准备下一轮累积
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        # 等待 GPU 操作完成（确保时间测量准确）
        torch.cuda.synchronize()

        # 更新进度显示
        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # 如果提供了 TensorBoard writer，记录各损失分量（方便调试）
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            # epoch_1000x：将 epoch 进度转化为连续整数，方便在 TensorBoard 上显示平滑曲线
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss',             loss_value,          epoch_1000x)
            log_writer.add_scalar('train/loss_cls',   loss_cls.item(),     epoch_1000x)
            log_writer.add_scalar('train/loss_uaml',  loss_uaml.item(),    epoch_1000x)
            log_writer.add_scalar('train/loss_fdcm',  loss_fdcm.item(),    epoch_1000x)
            log_writer.add_scalar('train/loss_soa',   loss_soa.item(),     epoch_1000x)

    # 多 GPU 训练时，同步各进程的统计量（取全局均值）
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    # 返回本 epoch 的平均指标（用于日志记录）
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, args=None):
    """
    在验证集或测试集上进行推理并计算评估指标。

    @torch.no_grad()：禁用梯度计算，节省显存（评估时不需要反向传播）。

    流程：
      1. 对所有批次进行推理，收集预测概率和真实标签
      2. 拼接所有批次的结果（在 NumPy 层面操作，节省 GPU 显存）
      3. 调用 compute_metrics 计算综合指标

    注意事项：
    - 使用 AMP autocast 加速推理（即使不需要梯度，fp16 推理也更快）
    - 输出是 sigmoid 概率（多标签）而非 softmax（单标签）
    - 评估时模型处于 eval 模式（Dropout 关闭，BatchNorm 使用统计量）

    Args:
        data_loader: 验证集或测试集的 DataLoader。
        model: 训练好的模型（可能被 DDP 包装）。
        device: 计算设备。
        args: 命令行参数（当前此函数未使用，保留接口）。

    Returns:
        dict: 评估指标字典，包含 f1、kappa、auc 等，用于保存 checkpoint 和日志。
    """
    model.eval()  # 关闭 Dropout，BN 使用运行统计量
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    all_probs   = []  # 收集所有批次的预测概率（列表，后续 concatenate）
    all_targets = []  # 收集所有批次的真实标签

    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]   # (B, 3, 224, 224)
        target = batch[1]   # (B, num_classes)
        # batch[2] 是文件名（字符串列表），评估时不需要

        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # AMP 混合精度推理（fp16 前向传播，加速 ~2x）
        with torch.amp.autocast('cuda'):
            output, _ = model(images)
            # output: (B, num_classes) logit
            # _: outputlist（推理时不需要中间输出）

        # 将 logit 转化为概率（sigmoid 适合多标签，每个类别独立）
        probs = torch.sigmoid(output)   # (B, num_classes)，值域 (0, 1)

        # 移回 CPU 并转 NumPy（避免占用 GPU 显存）
        all_probs.append(probs.cpu().numpy())
        all_targets.append(target.cpu().numpy())

    # 将所有批次拼接成完整的矩阵
    all_probs   = np.concatenate(all_probs,   axis=0)   # (N_total, num_classes)
    all_targets = np.concatenate(all_targets, axis=0)   # (N_total, num_classes)

    # 计算并打印综合指标
    metrics = compute_metrics(all_probs, all_targets, threshold=0.5)
    print(f"Evaluation Results:")
    print(f"F1-Score: {metrics['f1']:.4f} | Kappa: {metrics['kappa']:.4f} | AUC: {metrics['auc']:.4f}")

    return metrics
