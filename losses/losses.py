# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# losses/losses.py
#
# 本文件实现 RetExpert 使用的长尾多标签分类损失函数：
#   - AsymmetricLoss（ASL）：非对称损失，基础版本
#   - AsymmetricLossOptimized：ASL 的内存优化版本
#   - ASLSingleLabel：单标签场景的 ASL
#   - Ralloss：Rank-Adaptive Loss（RetExpert 的主分类损失）
#
# 背景（长尾分布问题）：
#   眼底多病变数据集存在严重长尾分布，例如 MuReD 中：
#     NORMAL：400+ 样本  vs  CRVO：28 样本（相差 14 倍以上）
#   传统 BCE 对正负样本等权处理，导致模型倾向于预测多数类（NORMAL），
#     忽略稀有但临床重要的疾病（如 CRVO、CNV 等）。
#   ASL 和 Ralloss 通过非对称聚焦机制，对"容易的负样本"降低权重，
#   从而让模型更关注困难的正样本（稀有疾病）。

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """
    非对称损失（Asymmetric Loss, ASL）。

    改进自 Focal Loss，关键改进：
    1. 非对称聚焦：正样本用 gamma_pos，负样本用 gamma_neg（gamma_neg > gamma_pos）
       使模型更关注正样本（稀有疾病），降低大量负样本（非患病类）的权重。
    2. 概率偏移（Asymmetric Clipping）：将负样本概率上移 clip，
       使负样本的梯度更早消失，进一步降低"简单负样本"的贡献。

    Args:
        gamma_neg (float): 负样本的聚焦参数，越大越忽略简单负样本，默认 4。
        gamma_pos (float): 正样本的聚焦参数，默认 1。
        clip (float): 负样本概率偏移量（0.05 意味着将 p_neg 上移 0.05），默认 0.05。
        eps (float): 防止 log(0) 的数值稳定项。
        disable_torch_grad_focal_loss: 聚焦权重计算时禁用梯度（节省内存）。
    """
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=True):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps

    def forward(self, x, y):
        """
        Args:
            x (Tensor): 模型输出 logit，形状 (B, C)
            y (Tensor): 多标签二值目标，形状 (B, C)，值为 0 或 1

        Returns:
            loss (Tensor): 标量损失（所有批次、所有类别求和后取负号）
        """
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid          # 正样本方向的概率 p
        xs_neg = 1 - x_sigmoid      # 负样本方向的概率 1-p

        # 概率偏移（Asymmetric Clipping）：负样本概率上移 clip
        # 使 p_neg 在 [clip, 1+clip] 再 clamp 到 [clip, 1]
        # 当 p_neg 已经很大（模型已经不确定）时效果更明显
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # 基础交叉熵：BCE = -y×log(p) - (1-y)×log(1-p)
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # 非对称聚焦权重：(1-pt)^gamma
        # pt = p（正样本）或 1-p（负样本）
        # 对"容易"的样本（pt 接近 1），权重接近 0，减少其对梯度的贡献
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)  # 聚焦权重不参与梯度计算（节省内存）
            pt0 = xs_pos * y                   # 正样本处的概率（仅正样本位置非零）
            pt1 = xs_neg * (1 - y)             # 负样本处的概率（仅负样本位置非零）
            pt = pt0 + pt1                     # 合并（每个位置只有一个非零）
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)  # 非对称 gamma
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)                 # 聚焦权重
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w   # 加权

        return -loss.sum()  # 取负（因为 log 是负数，取负使损失为正值）


class AsymmetricLossOptimized(nn.Module):
    """
    AsymmetricLoss 的内存优化版本，使用 inplace 操作减少显存分配。
    逻辑与 AsymmetricLoss 完全相同，适合大批次训练时使用。
    """
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=False):
        super(AsymmetricLossOptimized, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        # 预先声明中间变量，避免每次 forward 重新分配内存
        self.targets = self.anti_targets = self.xs_pos = self.xs_neg = self.asymmetric_w = self.loss = None

    def forward(self, x, y):
        self.targets = y
        self.anti_targets = 1 - y

        self.xs_pos = torch.sigmoid(x)
        self.xs_neg = 1.0 - self.xs_pos

        if self.clip is not None and self.clip > 0:
            self.xs_neg.add_(self.clip).clamp_(max=1)  # inplace 操作

        self.loss = self.targets * torch.log(self.xs_pos.clamp(min=self.eps))
        self.loss.add_(self.anti_targets * torch.log(self.xs_neg.clamp(min=self.eps)))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            self.xs_pos = self.xs_pos * self.targets
            self.xs_neg = self.xs_neg * self.anti_targets
            self.asymmetric_w = torch.pow(1 - self.xs_pos - self.xs_neg,
                                          self.gamma_pos * self.targets + self.gamma_neg * self.anti_targets)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            self.loss *= self.asymmetric_w

        return -self.loss.sum()


class ASLSingleLabel(nn.Module):
    """
    单标签分类场景的 ASL，使用 softmax 而非 sigmoid。
    RetExpert 使用的是多标签场景（Ralloss），此类备用。
    """
    def __init__(self, gamma_pos=0, gamma_neg=4, eps: float = 0.1, reduction='mean'):
        super(ASLSingleLabel, self).__init__()
        self.eps = eps
        self.logsoftmax = nn.LogSoftmax(dim=-1)
        self.targets_classes = []
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.reduction = reduction

    def forward(self, inputs, target):
        num_classes = inputs.size()[-1]
        log_preds = self.logsoftmax(inputs)
        self.targets_classes = torch.zeros_like(inputs).scatter_(1, target.long().unsqueeze(1), 1)

        targets = self.targets_classes
        anti_targets = 1 - targets
        xs_pos = torch.exp(log_preds)
        xs_neg = 1 - xs_pos
        xs_pos = xs_pos * targets
        xs_neg = xs_neg * anti_targets
        asymmetric_w = torch.pow(1 - xs_pos - xs_neg,
                                 self.gamma_pos * targets + self.gamma_neg * anti_targets)
        log_preds = log_preds * asymmetric_w

        if self.eps > 0:  # 标签平滑（防止模型过于自信）
            self.targets_classes = self.targets_classes.mul(1 - self.eps).add(self.eps / num_classes)

        loss = -self.targets_classes.mul(log_preds)
        loss = loss.sum(dim=-1)
        if self.reduction == 'mean':
            loss = loss.mean()
        return loss


class Ralloss(nn.Module):
    """
    Rank-Adaptive Loss（RAL）：RetExpert 的主分类损失。

    在 ASL 基础上改进（论文引用[54]）：
    1. 正样本用 Taylor 展开近似 log，使梯度对概率值的变化更敏感
    2. 负样本使用 rank-adaptive 权重 (λ - p) × p² × (λ - (1-p))
       λ=1.5 是排名自适应参数，使 loss 对"接近决策边界的负样本"给予更大惩罚
    3. 保留 ASL 的非对称聚焦机制

    配置（train.py 中的调用）：
        criterion_cls = Ralloss(gamma_neg=2, gamma_pos=0, clip=0.05, eps=1e-8,
                                lamb=1.5, epsilon_neg=0.0, epsilon_pos=1.0)
        注意：gamma_pos=0 意味着正样本不做聚焦衰减（不放弃难正样本）

    Args:
        gamma_neg (float): 负样本聚焦参数，默认 4（RetExpert 用 2）。
        gamma_pos (float): 正样本聚焦参数，默认 0（不对正样本做聚焦衰减）。
        clip (float): 负样本概率偏移量，默认 0.05。
        eps (float): 数值稳定项。
        lamb (float): 排名自适应参数 λ，默认 1.5。
        epsilon_pos (float): 正样本 Taylor 展开的一阶系数，默认 1.0。
        epsilon_pos_pow (float): 正样本 Taylor 展开的二阶系数，默认 -2.5。
        epsilon_neg (float): 负样本附加项系数，默认 0.0（不启用）。
    """
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8,
                 lamb=1.5, epsilon_neg=0.0, epsilon_pos=1.0, epsilon_pos_pow=-2.5,
                 disable_torch_grad_focal_loss=False):
        super(Ralloss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        self.epsilon_pos = epsilon_pos          # 正样本 Taylor 一阶系数
        self.epsilon_neg = epsilon_neg          # 负样本附加项系数
        self.epsilon_pos_pow = epsilon_pos_pow  # 正样本 Taylor 二阶系数（负数，凹函数修正）
        self.margin = 1.0
        self.lamb = lamb   # 排名自适应参数 λ

    def forward(self, x, y):
        """
        Args:
            x (Tensor): 模型输出 logit，(B, C)
            y (Tensor): 多标签二值目标，(B, C)

        Returns:
            loss (Tensor): 标量损失
        """
        x_sigmoid = torch.sigmoid(x)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        # 概率偏移（同 ASL）
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # ---- 正样本损失（Taylor 展开近似）----
        # 标准 BCE 正样本项：log(p)
        # Taylor 近似：log(p) + ε × (1-p) + ε_pow × 0.5 × (1-p)²
        # 这使得损失对"接近正确预测但还不够自信"的样本更加敏感
        los_pos = y * (
            torch.log(xs_pos.clamp(min=self.eps))
            + self.epsilon_pos * (1 - xs_pos.clamp(min=self.eps))
            + self.epsilon_pos_pow * 0.5 * torch.pow(1 - xs_pos.clamp(min=self.eps), 2)
        )

        # ---- 负样本损失（排名自适应加权）----
        # 标准负样本 BCE：log(1-p)
        # RAL 额外乘以排名自适应因子：(λ - p) × p² × (λ - (1-p))
        #   当 p 接近 λ=1.5 时权重最大（这种情况不会发生，因为 p<1）
        #   实际上这个因子在 p 接近 0.5（决策边界）时较大，
        #   给"难区分的负样本"更大的惩罚
        los_neg = (1 - y) * (
            torch.log(xs_neg.clamp(min=self.eps))
            + self.epsilon_neg * xs_neg.clamp(min=self.eps)
        ) * (self.lamb - x_sigmoid) * x_sigmoid ** 2 * (self.lamb - xs_neg)

        loss = los_pos + los_neg

        # 非对称聚焦（同 ASL）
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum()
