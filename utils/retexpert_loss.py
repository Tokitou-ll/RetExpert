# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# losses/retexpert_loss.py
#
# 本文件实现 RetExpert 的三个辅助损失函数（论文 Methods 训练策略部分）：
#   1. UAML（Uncertainty-Aware Multi-Label Learning）：不确定性感知多标签学习
#   2. FDCM（Fundus Disease Co-occurrence Matrix）：疾病共现矩阵正则化
#   3. SOA/KLD（Stochastic One-hot Activation）：随机单热激活的 KL 散度损失
#
# 完整 loss 公式（论文 Methods）：
#   L_total = L_RAL + β·L_UAML + γ·L_FDCM + α·L_SOA
#   其中 β=0.1，γ=0.1，α=0.1（默认超参数）

import torch
import torch.nn as nn
from torch.nn import functional as F


class RetExpertLoss(nn.Module):
    """
    RetExpert 的复合辅助损失模块。

    Args:
        num_classes (int): 疾病类别数（MuReD=20，ODIR=8）。
        device (torch.device): 计算设备。
        fdcm_matrix (Tensor, optional): 疾病共现矩阵，形状 (C, C)。
                                        None 时跳过 FDCM 损失计算。
        alpha_kl (float): SOA 损失的温度缩放系数，默认 2.0。
                          较大的值使分布更平滑，较小的值使分布更尖锐。
    """
    def __init__(self, num_classes, device, fdcm_matrix=None, alpha_kl=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.device = device
        self.alpha_kl = alpha_kl

        # 将 FDCM 矩阵转换为损失目标格式：
        # 论文 Eq.5 的目标是 (1 - m_ij)，其中 m_ij 是共现系数（越大=越常共现）
        # (1 - m_ij) 表示"两病之间的差异度目标"：
        #   m_ij=1（完全相关）→ 目标=0  → 预测概率应接近（(p_i-p_j)²→0）
        #   m_ij=0（互斥）    → 目标=1  → 预测概率应远离（(p_i-p_j)²→1）
        if fdcm_matrix is not None:
            self.fdcm_matrix = 1.0 - fdcm_matrix.to(device)
        else:
            self.fdcm_matrix = None

    # =========================================================================
    # 1. UAML 损失（不确定性感知多标签学习）
    # =========================================================================

    def _kl_divergence(self, alpha):
        """
        计算 Dirichlet 分布的 KL 散度（UAML 的正则项）。

        原理（Evidential Deep Learning）：
        将模型输出解释为 Dirichlet 分布的参数 alpha，
        KL(Dir(alpha) || Dir(1)) 衡量当前预测分布偏离均匀分布的程度。
        这个 KL 项作为正则化，防止模型对不确定样本过于自信。

        Args:
            alpha (Tensor): Dirichlet 参数，形状 (B, C)，所有元素 >= 1
                            alpha = evidence + 1，evidence = softplus(logits) >= 0

        Returns:
            kl (Tensor): KL 散度，形状 (B, 1)
        """
        # 均匀 Dirichlet 基准分布 Beta = Dir(1, 1, ..., 1)
        beta = torch.ones((1, self.num_classes)).to(self.device)

        # 参数求和（Dirichlet 分布的"强度"）
        S_alpha = torch.sum(alpha, dim=1, keepdim=True)   # (B, 1)
        S_beta = torch.sum(beta, dim=1, keepdim=True)     # (1, 1) = num_classes

        # log B(alpha)：Dirichlet 归一化常数的对数
        # log B(alpha) = sum(lgamma(alpha_i)) - lgamma(sum(alpha_i))
        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)

        # Digamma 函数（lgamma 的导数）用于计算 Dirichlet 分布的期望对数
        dg0 = torch.digamma(S_alpha)   # digamma(sum(alpha))
        dg1 = torch.digamma(alpha)     # digamma(alpha_i)，形状 (B, C)

        # KL(Dir(alpha) || Dir(beta)) 的解析公式
        kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
        return kl   # (B, 1)

    def uaml_loss(self, outputs, targets, epoch, max_epochs):
        """
        UAML 损失：不确定性感知多标签学习（论文 Methods 第二节）。

        核心思想：
        传统多标签损失对所有类别的预测等权重，但临床中眼科医生对
        不同疾病的诊断把握不同。UAML 为每个类别单独估计不确定度 u_k，
        对高不确定度的预测降低惩罚权重，避免模糊样本主导训练。

        实现方式（Evidential Deep Learning）：
        将模型输出视为 Dirichlet 分布参数，计算：
          evidence_k = softplus(logit_k) >= 0（非负证据量）
          alpha_k = evidence_k + 1           （Dirichlet 参数，>= 1）
          u_k = 1 / alpha_k                  （不确定度，alpha 越大越确定）

        损失组成：
          L_UAML = mean(A + annealing_coef × B) + 0.1 × mean(cun_ce)
          其中：
          A = 多标签 Digamma 交叉熵（主分类损失）
          B = KL 散度正则化（带退火系数，训练初期 B 很小，后期逐渐增大）
          cun_ce = 不确定度加权的交叉熵（对高不确定的正样本降低惩罚）

        Args:
            outputs (Tensor): 模型输出 logit，形状 (B, C)
            targets (Tensor): 多标签 one-hot 标注，形状 (B, C)，值为 0 或 1
            epoch (int): 当前训练轮次（用于 KL 退火）
            max_epochs (int): 总训练轮次

        Returns:
            total_loss (Tensor): UAML 标量损失
            u_k (Tensor): 各类别不确定度，形状 (B, C)，用于 TTA 阶段的伪标签加权
        """
        # Step 1：将 logit 转化为非负证据（softplus 保证输出非负）
        evidences = F.softplus(outputs)   # (B, C)，值域 [0, +∞)
        alpha = evidences + 1             # Dirichlet 参数，值域 [1, +∞)

        S = torch.sum(alpha, dim=1, keepdim=True)   # 强度和 S = sum(alpha_k)
        E = alpha - 1                               # 证据量 E = alpha - 1

        # Step 2：Digamma 交叉熵（替代普通 BCE）
        # 直觉：当 alpha_k 很大（证据充足）时，digamma(alpha_k) → log(alpha_k)，
        # 此项接近普通的 log 损失；当证据不足时自动给予宽容。
        # 只对正样本（targets=1）计算，负样本不贡献 A。
        A = torch.sum(targets * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
        # (B, 1)，值域 (-∞, 0]

        # Step 3：KL 散度正则化（退火策略，训练初期轻惩罚，后期重惩罚）
        # annealing_coef 从 0 线性增长到 1（在 max_epochs 轮内完成）
        # 这避免训练初期 KL 项主导，让模型先学到基本的分类能力
        annealing_coef = min(1, epoch / max_epochs)
        alp = E * (1 - targets) + 1   # 只对负样本类别的证据做正则化
        B = annealing_coef * self._kl_divergence(alp)   # (B, 1)

        basic_loss = torch.mean(A + B)   # 标量

        # Step 4：不确定度感知的类别惩罚
        # u_k = 1/alpha_k：alpha_k 越大（越确定）→ u_k 越小 → 惩罚越轻
        # p_k = sigmoid(logit_k)：普通的预测概率
        u_k = 1.0 / alpha          # 不确定度，形状 (B, C)，值域 (0, 1]
        p_k = torch.sigmoid(outputs)

        # 对"模型不确定但标签为正"的情况加额外惩罚（促使模型降低这类不确定度）
        lambda_factor = 0.1
        cun_ce_u = u_k * targets * torch.log(p_k + 1e-10)   # 只对正样本生效
        cun_ce = -torch.sum(cun_ce_u, dim=1, keepdim=True)   # (B, 1)

        total_loss = torch.mean(basic_loss + lambda_factor * cun_ce)

        return total_loss, u_k

    # =========================================================================
    # 2. FDCM 损失（疾病共现矩阵正则化）
    # =========================================================================

    def fdcm_loss(self, outputs):
        """
        FDCM 损失：用疾病共现先验知识约束模型预测（论文 Eq.5）。

        核心思想：
        眼底疾病之间存在医学上的共现规律，例如：
          - DR（糖尿病视网膜病变）和 HTR（高血压视网膜病变）经常同时出现
          - NORMAL（正常）与任何疾病不共存
        若模型预测"NORMAL=0.9 且 DR=0.9"这类互斥组合，FDCM 损失会惩罚它。

        论文公式（Eq.5）：
          L_FDCM = (1/N) × Σ_n Σ_{i≤j} |(p_i - p_j)² - (1 - m_ij)²|
          其中 m_ij 是疾病 i 和 j 的共现系数（来自 FDCM 矩阵）

        当前代码实现：
          使用 MSE 损失近似（将绝对值换为平方误差，目标为 (1-m_ij) 而非 (1-m_ij)²）
          L_FDCM ≈ MSE((p_i - p_j)², (1 - m_ij))

        Args:
            outputs (Tensor): 模型 logit，形状 (B, C)

        Returns:
            loss (Tensor): FDCM 标量损失
        """
        if self.fdcm_matrix is None:
            return torch.tensor(0.0).to(self.device)

        if self.fdcm_matrix.device != outputs.device:
            self.fdcm_matrix = self.fdcm_matrix.to(outputs.device)

        # Step 1：将 logit 转化为概率
        probs = torch.sigmoid(outputs)   # (B, C)，值域 (0, 1)

        # Step 2：高效计算所有疾病对的 (p_i - p_j)² 矩阵
        # 利用展开公式：(a-b)² = a² + b² - 2ab
        p_squared = probs ** 2   # (B, C)

        # 广播展开：(B, C, C) 矩阵，[b, i, j] = p_i²
        p_squared_stack = p_squared.unsqueeze(-1).repeat(1, 1, self.num_classes)
        # [b, i, j] = p_j²（转置得到）
        pT_squared_stack = p_squared_stack.transpose(1, 2)

        # [b, i, j] = p_i × p_j（外积）
        p_pT = torch.bmm(probs.unsqueeze(2), probs.unsqueeze(1))
        two_p_pT = 2 * p_pT

        # 最终 [b, i, j] = (p_i - p_j)²
        predicted_cooccurrence = p_squared_stack - two_p_pT + pT_squared_stack
        # 形状 (B, C, C)

        # Step 3：与 FDCM 目标矩阵计算 MSE
        # self.fdcm_matrix = 1 - m_ij，形状 (C, C)，扩展到 (B, C, C)
        label_cooccurrence_expanded = self.fdcm_matrix.unsqueeze(0).expand(probs.size(0), -1, -1)

        # MSE 鼓励 (p_i - p_j)² 接近 (1 - m_ij)：
        #   高共现疾病（m_ij 大）→ (1-m_ij) 小 → 要求 |p_i - p_j| 小（预测相近）
        #   互斥疾病（m_ij=0）   → (1-m_ij)=1 → 要求 |p_i - p_j| 大（预测差异大）
        loss = F.mse_loss(predicted_cooccurrence, label_cooccurrence_expanded, reduction='mean')

        return loss

    # =========================================================================
    # 3. SOA/KLD 损失（随机单热激活的 KL 散度）
    # =========================================================================

    def soa_kld_loss(self, outputs, outputs_rb):
        """
        SOA 损失：对随机中间 Block 的输出施加 KL 散度约束（论文 Eq.1）。

        核心思想（SOA = Stochastic One-hot Activation）：
        ViT 有 24 个 Block，每个 Block 的 Adapter 独立训练可能导致各自过拟合。
        SOA 策略：在每次训练迭代中，随机选取第 I 个 Block（I ∈ {1,...,23}）的输出，
        用 KLD 约束它接近最终第 24 个 Block 的输出。
        这迫使所有中间 Block 都保持与最终输出语义一致，增强泛化能力。

        论文公式（Eq.1）：
          L_KLD = D_KL(f^K_AKU || f^I_AKU)
                = E_x[log f^K_AKU(x) - log f^I_AKU(x)]
          其中 K=24（最终 Block），I 随机从 {1,...,K-1} 采样

        实现细节：
        - outputs：最终分类 logit（第 24 个 Block → head）
        - outputs_rb：随机 Block 的分类 logit（第 I 个 Block → head）
        - 用 logsigmoid 将 logit 转为对数概率（多标签场景用 sigmoid 而非 softmax）
        - alpha_kl 是温度系数，控制分布的平滑程度

        Args:
            outputs (Tensor): 最终输出 logit，(B, C)
            outputs_rb (Tensor): 随机 Block 的 logit，(B, C)

        Returns:
            loss (Tensor): SOA 标量损失（可能为负，因为使用了 log_target=True）
        """
        if outputs_rb is None:
            return torch.tensor(0.0).to(self.device)

        # F.kl_div(input, target) 计算 KL(target || input)
        # 使用 log_target=True 时 target 也是对数形式，数值更稳定
        # alpha_kl 是温度：outputs / alpha_kl 使分布更平滑（值越大越平）
        loss = F.kl_div(
            F.logsigmoid(outputs_rb / self.alpha_kl),   # log q（随机 Block，作为 input）
            F.logsigmoid(outputs / self.alpha_kl),       # log p（最终输出，作为 target）
            reduction='sum',
            log_target=True   # target 已是对数形式
        ) * (self.alpha_kl ** 2) / outputs_rb.numel()
        # 除以 numel 归一化（使损失量级与 batch size 和类别数无关）
        # 乘以 alpha_kl² 是温度缩放后的修正系数（类似知识蒸馏的温度补偿）

        return loss

    # =========================================================================
    # 整合 forward
    # =========================================================================

    def forward(self, outputs, targets, epoch, max_epochs, outputs_rb=None):
        """
        计算三个辅助损失分量，由外部（train.py）加权后加入总损失。

        在 train.py 中的调用方式：
            loss_uaml, loss_fdcm, loss_soa, u_k = criterion_aux(
                outputs, targets, epoch, args.epochs, outputs_rb
            )
            loss = loss_cls + β*loss_uaml + γ*loss_fdcm + α*loss_soa

        Args:
            outputs (Tensor): 最终分类 logit，(B, C)
            targets (Tensor): 多标签标注，(B, C)
            epoch (int): 当前 epoch（供 UAML 退火使用）
            max_epochs (int): 总 epoch 数
            outputs_rb (Tensor, optional): 随机 Block 的 logit，(B, C)

        Returns:
            loss_uaml (Tensor): UAML 损失（标量）
            loss_fdcm (Tensor): FDCM 损失（标量）
            loss_soa  (Tensor): SOA/KLD 损失（标量）
            un_scores (Tensor): 各类别不确定度，(B, C)，供 TTA 使用
        """
        loss_uaml, un_scores = self.uaml_loss(outputs, targets, epoch, max_epochs)
        loss_fdcm = self.fdcm_loss(outputs)
        loss_soa = self.soa_kld_loss(outputs, outputs_rb)

        return loss_uaml, loss_fdcm, loss_soa, un_scores
