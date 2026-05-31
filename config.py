# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# config.py
#
# 本文件是全局配置中心，定义：
#   1. 图像归一化常量
#   2. 数据集元数据（类别名称、类别数、默认路径）
#   3. 参数冻结/解冻策略（控制训练哪些层）
#
# 其他模块通过 get_dataset_config() 获取数据集配置，
# 通过 set_trainable_parameters() 控制模型的可训练参数。

import os

# ==============================================================================
# 1. 图像归一化常量
# ==============================================================================
# 使用 ImageNet 的均值和标准差，与 RETFound 预训练时保持一致。
# 含义：将像素值从 [0, 1] 归一化为均值约为 0、标准差约为 1 的分布，
# 有助于模型快速收敛，减少不同通道间的量级差异。
IMAGENET_DEFAULT_MEAN = [0.485, 0.456, 0.406]  # RGB 三通道均值
IMAGENET_DEFAULT_STD  = [0.229, 0.224, 0.225]  # RGB 三通道标准差

# 默认输入图像尺寸（ViT-Large 的标准输入）
DEFAULT_INPUT_SIZE = 224

# ==============================================================================
# 2. 数据集配置（DATASET_CONFIGS）
# ==============================================================================
# 每个数据集的配置包含：
#   - num_classes：分类类别数
#   - class_names：类别名称列表（顺序必须与 CSV/Excel 的列顺序完全一致）
#   - default_path：默认数据路径（可被命令行参数覆盖）
#   - fdcm_key：对应的 FDCM 矩阵名称（None 表示该数据集不使用 FDCM 损失）
#
# 注意：class_names 的顺序决定了标签向量中每个位置代表哪个疾病，
# 这与 FDCM 矩阵的行/列顺序也必须保持一致。

DATASET_CONFIGS = {

    # ---- MuReD：20 类多标签眼底病变数据集（主训练集）----
    # 来源：多个公开眼底图像子集合并重标注
    # 特点：长尾分布严重，20 个类别样本数相差悬殊
    'MuReD': {
        'num_classes': 20,
        'class_names': [
            'DR',    # Diabetic Retinopathy（糖尿病性视网膜病变）
            'NORMAL',# 正常眼底
            'MH',    # Macular Hole（黄斑裂孔）
            'ODC',   # Optic Disc Cupping（视盘杯增大）
            'TSLN',  # Tessellation（豹纹状眼底，常见于高度近视）
            'ARMD',  # Age-related Macular Degeneration（老年性黄斑变性）
            'DN',    # Diabetic Neuropathy（糖尿病神经病变）
            'MYA',   # Myopia（近视性黄斑变性）
            'BRVO',  # Branch Retinal Vein Occlusion（分支视网膜静脉阻塞）
            'ODP',   # Optic Disc Pallor（视盘苍白）
            'CRVO',  # Central Retinal Vein Occlusion（中央视网膜静脉阻塞）
            'CNV',   # Choroidal Neovascularization（脉络膜新生血管）
            'RS',    # Retinal Scars（视网膜瘢痕）
            'ODE',   # Optic Disc Edema（视盘水肿）
            'LS',    # Laser Scars（激光治疗瘢痕）
            'CSR',   # Central Serous Retinopathy（中心性浆液性视网膜病变）
            'HTR',   # Hypertensive Retinopathy（高血压性视网膜病变）
            'ASR',   # Arteriosclerotic Retinopathy（动脉硬化性视网膜病变）
            'CRS',   # Chorioretinal Scar（脉络膜视网膜瘢痕）
            'OTHER', # 其他不属于上述类别的眼底病变
        ],
        'default_path': './dataset/MuReD',
        'fdcm_key': 'MURED_FDCM',  # 对应 utils/constants.py 中的 MURED_FDCM
    },

    # ---- ODIR-5K：8 类眼科疾病数据集（来自国内竞赛）----
    # 来源：2019 年全国眼科 AI 大赛，来自多家医院的真实患者图像
    # 特点：左眼+右眼成对提供，8 类单标签（每张图只有一个主要诊断）
    'ODIR': {
        'num_classes': 8,
        'class_names': [
            'Normal',       # 正常
            'Diabetes',     # 糖尿病（含 DR）
            'Glaucoma',     # 青光眼
            'Cataract',     # 白内障
            'AMD',          # 年龄相关性黄斑变性
            'Hypertension', # 高血压视网膜病变
            'Myopia',       # 近视
            'Other',        # 其他疾病
        ],
        'default_path': './data/ODIR-5K',
        'fdcm_key': 'ODIR_FDCM',
    },

    # ---- Messidor：2 类 DR 可转诊分类（二分类）----
    # 用途：验证模型在简单 DR 筛查任务上的泛化能力
    # 不使用 FDCM（只有 2 类，共现矩阵意义不大）
    'Messidor': {
        'num_classes': 2,
        'class_names': ['Normal', 'DR_Referable'],
        'default_path': './data/Messidor2',
        'fdcm_key': None,  # 二分类不使用 FDCM
    },

    # ---- ADAM：AMD 检测数据集（TTA 跨域验证专用）----
    # 来源：ISBI 2020 AMD Detection Challenge
    # 用途：作为域外（OOD）测试集，验证 TTA（测试时自适应）的跨域能力
    # 注意：类别定义与 MuReD 相同（20 类），但只有 NORMAL 和 ARMD 有标注，
    #       其余 18 类填 0。这样可以复用 MuReD 训练好的模型做零样本推理。
    'ADAM': {
        'num_classes': 20,
        'class_names': [
            'DR', 'NORMAL', 'MH', 'ODC', 'TSLN',
            'ARMD', 'DN', 'MYA', 'BRVO', 'ODP',
            'CRVO', 'CNV', 'RS', 'ODE', 'LS',
            'CSR', 'HTR', 'ASR', 'CRS', 'OTHER'
        ],
        'default_path': './data/ADAM',
        'fdcm_key': None,  # TTA 验证集，不使用 FDCM 损失
    },
}

# ==============================================================================
# 3. 默认超参数（备用，实际训练由命令行参数控制）
# ==============================================================================
RET_EXPERT_DEFAULTS = {
    'adapter_dim': 64,       # Adapter 瓶颈维度
    'adapter_mode': 'AKU',   # Adapter 模式
    'beta_uncertain': 0.2,   # UAML 权重
    'gamma_reg': 0.05,       # FDCM 权重
    'alpha_rb_loss': 0.5,    # SOA 权重
}


# ==============================================================================
# 工具函数
# ==============================================================================

def get_dataset_config(dataset_name):
    """
    安全地获取数据集配置字典。

    Args:
        dataset_name (str): 数据集名称，如 'MuReD'、'ODIR'。

    Returns:
        dict: 包含 num_classes、class_names、default_path、fdcm_key 的配置字典。

    Raises:
        ValueError: 数据集名称不在 DATASET_CONFIGS 中时抛出，
                    并提示可用的数据集列表。
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            f"数据集 '{dataset_name}' 未在 config.py 中定义。\n"
            f"可用数据集：{list(DATASET_CONFIGS.keys())}\n"
            f"如需添加新数据集，请在 DATASET_CONFIGS 中添加对应条目。"
        )
    return DATASET_CONFIGS[dataset_name]


def set_trainable_parameters(model, mode):
    """
    根据微调策略（mode）设置模型中哪些参数参与训练。

    RetExpert 的核心设计是"冻结基础模型主干，只训练轻量附加组件"。
    不同的 mode 对应不同的训练阶段和实验目的：

    可用 mode 及其含义：

    | mode         | 可训练的参数                          | 适用场景                           |
    |--------------|--------------------------------------|------------------------------------|
    | 'adapter'    | adapter + projection + head + norm   | 论文推荐（FT+AdapHeadNorm），主训练 |
    | 'ttul'       | adapter + projection + norm          | TTA 的 TTUL 阶段（不更新 head）    |
    | 'head'       | 仅 head（线性分类层）                 | 线性探测基线实验                    |
    | 'last_blocks'| head + norm + 最后两个 Block         | 部分微调实验                        |
    | 'full'       | 所有参数                              | 全量微调（耗时，显存需求大）         |

    参数名称规律（以 ViT-Large 为例）：
        - 'adapter'   → att_adapters.x.* 或 mlp_adapters.x.*（adapter 的 rescale/bias）
        - 'projection'→ att_down_projections.x 或 att_up_projections.x（投影矩阵）
        - 'norm'      → blocks.x.norm1.* 或 blocks.x.norm2.*（LayerNorm 的 weight/bias）
        - 'head'      → head.weight 和 head.bias（分类层，维度 1024×num_classes）

    实验结论（论文 Fig.5）：
        FT+AdapHeadNorm（即 mode='adapter'）是最优策略，
        F1 比 FT+All（全量）和 FT+AdapHead 都更好，
        说明 Norm 层对适配新任务分布非常关键。

    Args:
        model: 不带 DDP 包装的模型（model_without_ddp），
               DDP 包装会改变参数名前缀（加 'module.'），影响名称匹配。
        mode (str): 微调策略名称（见上表）。

    Returns:
        ttul_params (list): 可训练参数列表，用于构建优化器或 TTA 优化器。
    """
    print(f"Setting trainable parameters for mode: {mode}")
    ttul_params = []

    # 特殊情况：全量微调，直接启用所有参数
    if mode == 'full':
        for p in model.parameters():
            p.requires_grad = True
            ttul_params.append(p)
        return ttul_params  # 注意：原代码此处 return 无返回值，已修正

    # 第一步：冻结所有参数（requires_grad=False）
    # 这是"只训练少量参数"策略的基础
    for p in model.parameters():
        p.requires_grad = False

    # 第二步：按 mode 解冻特定参数（requires_grad=True）
    for name, p in model.named_parameters():

        if mode == 'ttul':
            # TTA 的 TTUL 阶段（测试时无监督学习）：
            # 更新 Adapter + Projection + Norm，保持 head 冻结
            # 原因：head 依赖于任务标签分布，在无标签的测试时不应更新
            if 'adapter' in name or 'projection' in name or 'norm' in name:
                p.requires_grad = True
                ttul_params.append(p)

        elif mode == 'adapter':
            # 论文推荐的主训练策略（FT+AdapHeadNorm）：
            # 更新 Adapter + Projection + Head + Norm
            # 实验证明这是 F1 最优的配置（论文 Fig.5）
            if 'adapter' in name:      # AKU_Adapter 的 rescale/bias 参数
                p.requires_grad = True
                ttul_params.append(p)
            elif 'projection' in name: # att/mlp 的 down/up 投影矩阵
                p.requires_grad = True
                ttul_params.append(p)
            elif 'head' in name:       # 分类头（Linear: 1024 → num_classes）
                p.requires_grad = True
                ttul_params.append(p)
            elif 'norm' in name:       # 各 Block 的 LayerNorm（norm1, norm2）
                p.requires_grad = True
                ttul_params.append(p)

        elif mode == 'head':
            # 线性探测（Linear Probing）：只训练分类头
            # 用于评估预训练特征的质量（baseline 实验）
            if 'head' in name:
                p.requires_grad = True
                ttul_params.append(p)

        elif mode == 'last_blocks':
            # 部分微调：训练最后两个 Block + Head + Norm
            # 用于探索"解冻多少 Block 才够"的消融实验
            if 'head' in name or 'norm' in name:
                p.requires_grad = True
                ttul_params.append(p)
            elif 'blocks.23' in name or 'blocks.22' in name:
                # ViT-Large 共 24 个 Block（索引 0~23），此处解冻最后两个
                p.requires_grad = True
                ttul_params.append(p)

        else:
            # 未知 mode：退化为仅训练 head（安全的默认行为）
            if 'head' in name:
                p.requires_grad = True
                ttul_params.append(p)

    return ttul_params
