# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
#
# Official Implementation of the Paper:
# "RetExpert: A test-time clinically adaptive framework for detecting multiple
#  fundus diseases by harnessing ophthalmic foundation models"
#
# Authors: Hongyang Jiang, Zirong Liu, et al.
# Copyright (c) 2025 The Chinese University of Hong Kong & Wenzhou Medical University.
#
# Licensed under the MIT License.
# --------------------------------------------------------------------------

# models/vit_adapter.py
#
# 本文件实现 RetExpert 的核心模型架构：
#   - AKU_Adapter：轻量瓶颈 Adapter，插入到 ViT 的每个 Block 中
#   - RetExpertViT：带 Adapter 的 Vision Transformer，支持 SOA 策略
#
# 核心思想（论文 Methods 第一节）：
#   将 RETFound（眼科基础模型，ViT-Large 架构）的每个 Block 概念化为
#   一个"知识单元"（Knowledge Unit / KU），在每个 KU 中插入轻量 Adapter，
#   只训练 Adapter + Norm 层（约 6.45M 参数），冻结其余 303M 参数。
#   这样既保留了基础模型学到的眼科知识，又大幅降低了训练成本。

import torch
import torch.nn as nn
from functools import partial
import timm
from timm.models.vision_transformer import VisionTransformer, Block


class AKU_Adapter(nn.Module):
    """
    AKU（Adaptive Knowledge Unit）中的轻量瓶颈 Adapter 模块。

    结构（瓶颈设计，论文图2）：
        输入 x (B, SeqLen, 1024)
            ↓
        Down-Projection: 1024 → 64  （用 adapter_rescale 缩放权重）
            ↓
        GELU 激活 + Dropout
            ↓
        Up-Projection: 64 → 1024
            ↓
        + x (残差连接，保证初始化时 Adapter 是恒等映射)
            ↓
        输出 (B, SeqLen, 1024)

    关键设计：
    1. 参数外置（down_projection / up_projection 作为外部 ParameterList 传入）
       而非内置 nn.Linear。这样在 TTA 阶段可以方便地单独更新这些参数。
    2. adapter_rescale 初始化为 0（attention Adapter）或 Xavier（MLP Adapter）。
       当 rescale=0 时，Down-Projection 输出为 0，Adapter 退化为恒等映射，
       保证训练开始时不破坏预训练权重的特征分布。

    Args:
        adapter_dim (int): Adapter 的瓶颈维度，默认 64（1024 的 1/16）。
        hidden_dim (int): 输入/输出的特征维度，等于 ViT embed_dim = 1024。
        dropout (float): Dropout 概率，默认 0.1。
        position (str): 'att' 表示插在 Attention 前，'mlp' 表示插在 MLP 前。
                        两者初始化策略不同。
    """
    def __init__(self, adapter_dim, hidden_dim, dropout=0.1, position='att'):
        super().__init__()

        # adapter_rescale: 对 Down-Projection 权重的逐元素缩放因子，形状 (1, adapter_dim)
        # 初始化为 0（attention）或 Xavier（MLP），控制 Adapter 对原始特征的初始影响量
        self.adapter_rescale = nn.Parameter(torch.empty(1, adapter_dim))

        # 两个偏置项：adapter_bias 作用于 Up-Projection 输出（维度=hidden_dim=1024）
        #            adapter_bias_b 作用于 Down-Projection 输出（维度=adapter_dim=64）
        self.adapter_bias = nn.Parameter(torch.empty(hidden_dim))
        self.adapter_bias_b = nn.Parameter(torch.empty(adapter_dim))

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()  # GELU 是 ViT 系列的标准激活函数

        # 初始化策略：
        # - attention Adapter：rescale 全零 → 初始时 Adapter 输出为零（恒等映射）
        # - MLP Adapter：Xavier 均匀初始化 → 更活跃的初始状态
        if position == 'att':
            nn.init.zeros_(self.adapter_rescale)
        else:
            nn.init.xavier_uniform_(self.adapter_rescale)
        nn.init.zeros_(self.adapter_bias)
        nn.init.zeros_(self.adapter_bias_b)

    def forward(self, x, down_projection, up_projection):
        """
        Args:
            x (Tensor): 输入特征，形状 (B, SeqLen, hidden_dim=1024)
            down_projection (Parameter): 降维矩阵，形状 (1024, adapter_dim=64)
            up_projection (Parameter): 升维矩阵，形状 (adapter_dim=64, 1024)

        Returns:
            output (Tensor): 经 Adapter 变换后的特征，形状与 x 相同
        """
        # Step 1: Down-Projection（降维）
        # down_projection * self.adapter_rescale 是逐元素缩放（广播到列方向）
        # 当 adapter_rescale=0 时，整个 Down-Projection 输出为零
        adapter_output = torch.matmul(x, down_projection * self.adapter_rescale) + self.adapter_bias_b
        # (B, SeqLen, 1024) × (1024, 64) → (B, SeqLen, 64)

        # Step 2: 非线性激活 + Dropout（防止过拟合）
        adapter_output = self.activation(adapter_output)
        adapter_output = self.dropout(adapter_output)

        # Step 3: Up-Projection（升维）
        adapter_output = torch.matmul(adapter_output, up_projection) + self.adapter_bias
        # (B, SeqLen, 64) × (64, 1024) → (B, SeqLen, 1024)

        # Step 4: 残差连接（Adapter 输出加回原始输入）
        # 这确保了即使 Adapter 学到错误，原始信息也不会完全丢失
        output = adapter_output + x
        return output


class RetExpertViT(VisionTransformer):
    """
    RetExpert 的主干网络：在 timm 的 VisionTransformer 基础上插入 AKU Adapter。

    继承自 timm 的 VisionTransformer，主要修改：
    1. 在每个 Block 的 Attention 前插入 Attention Adapter（att_adapters）
    2. 在每个 Block 的 MLP 前插入 MLP Adapter（mlp_adapters，仅 AKU 模式）
    3. forward_features 中收集每个 Block 的中间输出（用于 SOA 损失）

    ViT-Large 规格（与 RETFound 对齐）：
        - depth=24（Block 数量，即 Transformer 层数）
        - embed_dim=1024（特征维度）
        - num_heads=16（多头注意力的头数）
        - patch_size=16（图像分块大小，224/16=14，共 196 个 patch + 1 CLS token = 197 个 token）

    adapter_mode 选项：
        - 'AKU'    ：Attention 前 + MLP 前都插入 Adapter（论文默认）
        - 'AKU_att'：仅在 Attention 前插入 Adapter
    """
    def __init__(self, adapter_mode='AKU', adapter_dim=64, **kwargs):
        # 先调用父类 VisionTransformer 的 __init__，构建标准 ViT 结构
        super().__init__(**kwargs)

        self.adapter_mode = adapter_mode
        self.depth = len(self.blocks)  # ViT-Large 有 24 个 Block

        # 根据 adapter_mode 初始化所有 Block 的 Adapter 参数
        if self.adapter_mode in ['AKU_att', 'AKU']:
            self._init_adapters(adapter_dim)

    def _init_adapters(self, adapter_dim):
        """
        为每个 ViT Block 初始化 Adapter 模块和投影矩阵。

        采用 ModuleList + ParameterList 的设计：
        - ModuleList 存储 AKU_Adapter 对象（含 rescale 和 bias 等参数）
        - ParameterList 存储对应的 Down/Up 投影矩阵（独立存储方便 TTA 时单独更新）

        深度=24，因此每种类型各创建 24 个 Adapter。
        """
        embed_dim = self.embed_dim  # 1024

        # ---- Attention Adapter 相关参数（每个 Block 一套）----
        self.att_adapters = nn.ModuleList()        # 24 个 AKU_Adapter 对象
        self.att_down_projections = nn.ParameterList()  # 24 个 (1024, 64) 矩阵
        self.att_up_projections = nn.ParameterList()    # 24 个 (64, 1024) 矩阵

        if self.adapter_mode == 'AKU':
            # ---- MLP Adapter 相关参数（仅 AKU 模式）----
            self.mlp_adapters = nn.ModuleList()
            self.mlp_down_projections = nn.ParameterList()
            self.mlp_up_projections = nn.ParameterList()

        for _ in range(self.depth):
            # 创建 Attention Adapter（rescale 初始化为 0）
            self.att_adapters.append(AKU_Adapter(adapter_dim, embed_dim, position='att'))

            # Attention 的投影矩阵（Xavier 均匀初始化）
            att_down = nn.Parameter(torch.empty(embed_dim, adapter_dim))
            att_up = nn.Parameter(torch.empty(adapter_dim, embed_dim))
            nn.init.xavier_uniform_(att_down)
            nn.init.xavier_uniform_(att_up)
            self.att_down_projections.append(att_down)
            self.att_up_projections.append(att_up)

            if self.adapter_mode == 'AKU':
                # 创建 MLP Adapter（rescale 初始化为 Xavier）
                self.mlp_adapters.append(AKU_Adapter(adapter_dim, embed_dim, position='mlp'))

                mlp_down = nn.Parameter(torch.empty(embed_dim, adapter_dim))
                mlp_up = nn.Parameter(torch.empty(adapter_dim, embed_dim))
                nn.init.xavier_uniform_(mlp_down)
                nn.init.xavier_uniform_(mlp_up)
                self.mlp_down_projections.append(mlp_down)
                self.mlp_up_projections.append(mlp_up)

    def forward_features(self, x):
        """
        带 Adapter 的前向传播，同时收集中间 Block 的输出用于 SOA 损失。

        标准 ViT Block 的数据流：
            x → Norm1 → Attention → LayerScale → DropPath → + Residual
              → Norm2 → MLP      → LayerScale → DropPath → + Residual

        RetExpert 修改（AKU 模式）：
            x → Norm1 → [AKU_Adapter] → Attention → LayerScale → DropPath → + Residual
              → Norm2 → [AKU_Adapter] → MLP       → LayerScale → DropPath → + Residual
            在每个 Block 结束后，将 head(CLS_token) 存入 outputlist

        Args:
            x (Tensor): 输入图像，形状 (B, 3, 224, 224)

        Returns:
            outcome (Tensor): 最终 CLS token 特征，形状 (B, embed_dim=1024)
            outputlist (list): 每个 Block 输出的分类 logit，长度=24，
                               每个元素形状 (B, num_classes=20)，用于 SOA 损失
        """
        B = x.shape[0]

        # Patch Embedding：将图像切成 196 个 16×16 的 patch，并映射到 1024 维
        x = self.patch_embed(x)
        # 此时 x: (B, 196, 1024)

        # 在序列开头拼接 CLS token（可学习参数，用于全局分类）
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, 1024)
        x = torch.cat((cls_tokens, x), dim=1)          # (B, 197, 1024)

        # 加上位置编码（让模型知道每个 patch 的空间位置）
        x = x + self.pos_embed   # (B, 197, 1024)
        x = self.pos_drop(x)

        # outputlist 收集每个 Block 的中间预测，供 SOA 损失使用
        # SOA（随机单热激活）：随机选一个中间 Block 的输出，
        # 用 KLD 让它接近最终输出，增强各 Block 的泛化能力（论文 Eq.1）
        outputlist = []

        for i, blk in enumerate(self.blocks):
            # ============ Attention 子层 ============
            x_resid = x          # 保存残差
            x = blk.norm1(x)     # LayerNorm 归一化

            # 插入 Attention Adapter（修改注意力的输入特征）
            if self.adapter_mode in ['AKU_att', 'AKU']:
                x = self.att_adapters[i](x, self.att_down_projections[i], self.att_up_projections[i])

            x = blk.attn(x)          # 多头自注意力
            x = blk.ls1(x)           # LayerScale（可学习的逐通道缩放）
            x = blk.drop_path1(x)    # Stochastic Depth（训练时随机丢弃路径）
            x = x + x_resid          # 残差连接

            # ============ MLP 子层 ============
            x_resid = x
            x = blk.norm2(x)         # LayerNorm 归一化

            # 插入 MLP Adapter（仅 AKU 模式）
            if self.adapter_mode == 'AKU':
                x = self.mlp_adapters[i](x, self.mlp_down_projections[i], self.mlp_up_projections[i])

            x = blk.mlp(x)           # 前馈网络（两层线性 + GELU）
            x = blk.ls2(x)
            x = blk.drop_path2(x)
            x = x + x_resid          # 残差连接

            # 收集当前 Block 的 CLS token，经分类头投影到 num_classes 维
            # x[:, 0] 取第 0 个 token（CLS token），形状 (B, 1024)
            # self.head 是线性分类头 Linear(1024, 20)
            # 注意：这里用的是"未经最终 Norm 的"特征，与最终输出略有不同
            outputlist.append(self.head(x[:, 0]))

        # ============ 最终输出 ============
        if self.global_pool:
            # 全局平均池化模式：对所有 patch token 取平均（忽略 CLS token）
            x = x[:, 1:, :].mean(dim=1)
            outcome = self.fc_norm(x)
        else:
            # CLS token 模式（RETFound 默认）：取 CLS token，经最终 LayerNorm
            x = self.norm(x)
            outcome = x[:, 0]   # (B, 1024)

        return outcome, outputlist

    def forward(self, x):
        """
        完整前向传播：特征提取 + 分类头。

        Args:
            x (Tensor): 输入图像，(B, 3, 224, 224)

        Returns:
            x (Tensor): 最终分类 logit，(B, num_classes=20)
            outputlist (list): 各 Block 的中间 logit，用于 SOA 损失
        """
        x, outputlist = self.forward_features(x)
        x = self.head(x)   # Linear(1024, 20)
        return x, outputlist


def build_retexpert_vit_large(num_classes=20, adapter_mode='AKU', pretrained=True, **kwargs):
    """
    构建 RetExpert-ViT-Large（Patch 16）模型。

    ViT-Large/16 规格（与 RETFound 完全对齐）：
        - patch_size = 16：224×224 图像被切成 14×14 = 196 个 patch
        - embed_dim = 1024：特征维度
        - depth = 24：Transformer Block 数量
        - num_heads = 16：注意力头数（每头维度 = 1024/16 = 64）
        - mlp_ratio = 4：MLP 隐藏层维度 = 4 × 1024 = 4096
        - qkv_bias = True：Q/K/V 投影使用偏置
        - norm_layer = LayerNorm：层归一化（eps=1e-6）

    Args:
        num_classes (int): 分类类别数，MuReD=20，ODIR=8。
        adapter_mode (str): Adapter 模式，'AKU'（默认）或 'AKU_att'。
        pretrained (bool): 是否使用预训练权重（构建完模型后在外部手动加载）。
        **kwargs: 额外参数传递给 RetExpertViT，如 adapter_dim。

    Returns:
        model (RetExpertViT): 构建好的 RetExpert 模型（未加载预训练权重）。
    """
    model = RetExpertViT(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=num_classes,
        adapter_mode=adapter_mode,
        **kwargs
    )
    return model
