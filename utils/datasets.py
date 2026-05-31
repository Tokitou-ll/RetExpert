# --------------------------------------------------------------------------
# RetExpert: A Test-time Clinically Adaptive Framework for Retinal Disease Detection
# --------------------------------------------------------------------------

# utils/datasets.py
#
# 本文件实现眼底图像数据集的加载逻辑：
#   1. crop_fundus_image：去除眼底图像的黑色边框
#   2. build_transform：构建训练/测试数据预处理流水线
#   3. BaseRetinaDataset：统一的多标签眼底数据集类
#   4. build_dataset：数据集构建入口函数
#
# 支持的数据集（由 config.py 的 DATASET_CONFIGS 定义）：
#   - MuReD：20 类多标签眼底病变数据集（主训练集）
#   - ODIR-5K：8 类眼科疾病数据集
#   - ADAM：AMD 检测数据集（仅用于 TTA 验证）

import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from config import get_dataset_config


# ============================================================
# 图像预处理工具
# ============================================================

def crop_fundus_image(image, threshold=10):
    """
    去除眼底图像的黑色边框，保留有效的视网膜区域（ROI）。

    眼底相机拍摄的图像通常在圆形视网膜区域外围有大量黑色像素（背景）。
    直接用含黑边的图像训练会浪费计算资源，也可能干扰卷积特征的提取。
    本函数通过像素强度阈值找到非黑色区域的边界框，进行裁剪。

    示例（简化说明）：
        原始图像：600×600，其中视网膜圆盘直径约 500px，边缘 50px 黑色
        裁剪后：约 500×500，包含完整视网膜区域

    实现步骤：
        1. 转灰度图（去除颜色信息，只看亮度）
        2. 二值化：灰度 > threshold 的像素为 True（视网膜区域），其余为 False
        3. 找到 True 区域的最小外接矩形（bounding box）
        4. 按 bounding box 裁剪原图

    注意：建议在数据集准备时离线预处理（保存裁剪后的图像），
    以避免每次训练时重复计算，提升数据加载速度。

    Args:
        image (PIL.Image or np.ndarray): 输入眼底图像（RGB）。
        threshold (int): 灰度阈值，低于此值视为黑色背景，默认 10。
                         过低可能裁剪不足，过高可能误裁有效区域。

    Returns:
        np.ndarray: 裁剪后的图像（RGB），无效区域已去除。
    """
    # PIL 图像转 NumPy 数组（height, width, 3）
    if isinstance(image, Image.Image):
        image = np.array(image)

    # 转灰度图（用于判断哪些像素属于背景）
    # 眼底背景是黑色（RGB 均接近 0），灰度值也接近 0
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image  # 已经是灰度图

    # 创建二值掩码：True 表示该像素属于视网膜区域
    mask = gray > threshold

    # 边界情况：图像完全黑（全是背景），直接返回原图
    if not np.any(mask):
        return image

    # 找到所有 True 像素的坐标，取极值得到 bounding box
    coords = np.argwhere(mask)          # 形状 (N, 2)，每行是 (row, col)
    y_min, x_min = coords.min(axis=0)  # bounding box 左上角
    y_max, x_max = coords.max(axis=0)  # bounding box 右下角

    # 按 bounding box 裁剪（+1 是因为 Python 切片不包含右端点）
    cropped_image = image[y_min:y_max + 1, x_min:x_max + 1]

    return cropped_image


# ============================================================
# 数据增强流水线
# ============================================================

def build_transform(is_train, args):
    """
    构建数据增强流水线（训练用重增强，测试用轻增强）。

    训练阶段（is_train == 'train'）：
        使用 timm 的 create_transform，包含：
        - RandomResizedCrop：随机裁剪并缩放到 input_size（如 224×224），
          增加数据多样性，提高模型对不同拍摄距离的鲁棒性
        - 颜色抖动（color_jitter）：随机改变亮度、对比度、饱和度
        - AutoAugment（aa='rand-m9-mstd0.5-inc1'）：自动选择最优增强策略
        - RandomErasing（reprob=0.25）：随机擦除部分区域，模拟遮挡
        - ImageNet 归一化：均值 [0.485, 0.456, 0.406]，标准差 [0.229, 0.224, 0.225]

    验证/测试阶段（is_train == 'val' or 'test'）：
        仅做确定性变换（不引入随机性），确保结果可复现：
        - Resize：先放大到 256（如果 input_size=224），
        - CenterCrop：从中心裁剪到 224×224
        - ToTensor + Normalize

    为什么用 ImageNet 均值/标准差：
        虽然是眼底图像，但 RETFound 的预训练权重是基于眼底图像微调的 ViT，
        而 ViT 的 patch embedding 层权重是在 ImageNet 预训练初始化的，
        因此沿用 ImageNet 归一化参数保持输入分布一致。

    Args:
        is_train (str): 'train'、'val' 或 'test'，决定使用哪种增强策略。
        args: 包含以下参数：
            - args.input_size (int): 目标图像大小，通常为 224
            - args.color_jitter (float): 颜色抖动强度，None 表示不使用
            - args.aa (str): AutoAugment 策略字符串
            - args.reprob (float): RandomErasing 概率
            - args.remode (str): RandomErasing 填充模式（'pixel' 用随机像素填充）
            - args.recount (int): RandomErasing 次数

    Returns:
        transform: torchvision Compose 对象，可对 PIL 图像调用。
    """
    # 使用 ImageNet 的均值和标准差（与 RETFound 预训练保持一致）
    mean = IMAGENET_DEFAULT_MEAN  # [0.485, 0.456, 0.406]
    std = IMAGENET_DEFAULT_STD    # [0.229, 0.224, 0.225]

    if is_train == 'train':
        # 训练增强：使用 timm 的 create_transform（内含多种最优增强策略）
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,       # 如 'rand-m9-mstd0.5-inc1'（RandAugment 变体）
            interpolation='bicubic',    # 双三次插值，质量优于双线性
            re_prob=args.reprob,        # RandomErasing 概率
            re_mode=args.remode,        # 填充模式
            re_count=args.recount,      # 擦除区域数量
            mean=mean,
            std=std,
        )
        return transform

    # 测试/验证增强：确定性变换
    t = []

    # 先放大再中心裁剪（标准 ViT 推理做法）
    # crop_pct = 224/256 ≈ 0.875，即图像的 87.5% 被用于最终裁剪
    if args.input_size <= 224:
        crop_pct = 224 / 256  # 约 0.875
    else:
        crop_pct = 1.0  # 大尺寸图像不放大
    size = int(args.input_size / crop_pct)  # 如 input_size=224 → size=256

    t.append(transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC))
    t.append(transforms.CenterCrop(args.input_size))   # 从中心裁剪到目标大小
    t.append(transforms.ToTensor())                    # PIL → Tensor，值域 [0,1]
    t.append(transforms.Normalize(mean, std))          # 归一化

    return transforms.Compose(t)


# ============================================================
# 数据集类
# ============================================================

class BaseRetinaDataset(Dataset):
    """
    统一的眼底疾病多标签分类数据集。

    支持从 CSV（MuReD、ADAM）或 Excel（ODIR）文件加载标注，
    图像存储在固定目录 images/ 下。

    数据集文件结构示例（MuReD）：
        dataset/MuReD/
        ├── train.csv      # 列：ID, DR, NORMAL, MH, ..., OTHER（共 21 列）
        ├── val.csv
        ├── test.csv
        └── images/
            ├── aria_c_25_1.tif
            ├── 1000.png
            └── ...

    CSV 格式（多标签二值矩阵）：
        ID            DR  NORMAL  MH  ODC  ...  OTHER
        aria_c_25_1   0   1       0   0    ...  0
        1000.png      1   0       0   1    ...  0
        注意：同一行可以有多个 1（多病共存）

    __getitem__ 返回三元组：(图像 Tensor, 标签 Tensor, 文件名)
    - 图像 Tensor：(3, 224, 224)，已归一化
    - 标签 Tensor：(num_classes,)，float32，值为 0 或 1
    - 文件名：str，用于调试和 TTA 结果追踪
    """
    def __init__(self, root, mode, dataset_name, transform=None, target_transform=None):
        """
        Args:
            root (str): 数据集根目录（如 './dataset/MuReD'）。
            mode (str): 数据集分割，'train'、'val' 或 'test'。
            dataset_name (str): 数据集名称，必须在 config.py 的 DATASET_CONFIGS 中定义。
            transform (callable, optional): 图像变换（由 build_transform 构建）。
            target_transform (callable, optional): 标签变换（通常为 None）。
        """
        self.root = root
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform

        # 从 config.py 获取该数据集的元信息（类别名称、类别数等）
        self.config = get_dataset_config(dataset_name)
        self.class_names = self.config['class_names']   # 如 ['DR', 'NORMAL', 'MH', ...]
        self.num_classes = self.config['num_classes']   # 如 20

        # 根据数据集类型确定标注文件路径和图像目录
        if dataset_name == 'ODIR':
            # ODIR 使用 Excel 格式（.xlsx），图像列名为 'Fundus'
            file_path = os.path.join(root, f'{mode}.xlsx')
            self.df = pd.read_excel(file_path)
            self.img_dir = os.path.join(root, 'ODIR-5K_Training_Dataset_Processed')
            self.id_col = 'Fundus'  # ODIR Excel 中存储文件名的列
        else:
            # MuReD / ADAM 使用 CSV 格式
            # mode='train' → 读取 train.csv；mode='val' → 读取 val.csv
            file_path = os.path.join(root, f'{mode}.csv')
            self.df = pd.read_csv(file_path)
            self.img_dir = os.path.join(root, 'images')
            self.id_col = self.df.columns[0]    # CSV 第一列通常是图像 ID
            if dataset_name == 'ADAM':
                self.id_col = 'id_code'  # ADAM 的 ID 列名固定为 'id_code'

        # 验证 CSV 中包含所有期望的类别列（快速定位数据格式错误）
        missing_cols = [c for c in self.class_names if c not in self.df.columns]
        if missing_cols:
            raise ValueError(f"CSV 文件 {file_path} 缺少列：{missing_cols}\n"
                             f"期望列：{self.class_names}")

        # 提取标签矩阵（N, num_classes）和图像 ID 列表（长度 N）
        self.labels = self.df[self.class_names].values    # NumPy 数组，int 类型
        self.image_ids = self.df[self.id_col].tolist()    # 字符串列表

    def __len__(self):
        """返回数据集样本数量（用于 DataLoader 计算批次数）。"""
        return len(self.labels)

    def _load_image(self, img_name):
        """
        鲁棒的图像加载：自动尝试多种文件扩展名。

        动机：MuReD 数据集混合了 .tif 和 .png 格式（来自多个子数据源），
        CSV 中的 ID 有时不带扩展名（如 'aria_c_25_1'），
        有时带扩展名（如 'train_1.png'）。
        通过依次尝试常见扩展名，统一处理这两种情况。

        Args:
            img_name (str or int): CSV 中的图像 ID（可能带或不带扩展名）。

        Returns:
            img (PIL.Image): 已转为 RGB 格式的图像。
            filename (str): 实际找到的文件名（含扩展名）。

        Raises:
            FileNotFoundError: 所有扩展名都找不到文件时抛出。
        """
        # 尝试的扩展名列表（空字符串表示 ID 已包含扩展名）
        extensions = ['', '.png', '.jpg', '.jpeg', '.tif', '.bmp', '.JPG']

        for ext in extensions:
            # 如果 ID 已经包含扩展名，直接用；否则追加候选扩展名
            if str(img_name).lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')):
                full_path = os.path.join(self.img_dir, str(img_name))
            else:
                full_path = os.path.join(self.img_dir, str(img_name) + ext)

            if os.path.exists(full_path):
                try:
                    # 转 RGB：确保所有图像（灰度/RGBA 等）统一为 3 通道
                    img = Image.open(full_path).convert("RGB")
                    return img, os.path.basename(full_path)
                except Exception as e:
                    print(f"图像加载失败 {full_path}: {e}")
                    continue  # 尝试下一个扩展名

        raise FileNotFoundError(
            f"找不到图像 '{img_name}'（已尝试扩展名：{extensions}）\n"
            f"搜索目录：{self.img_dir}"
        )

    def __getitem__(self, idx):
        """
        获取第 idx 个样本。

        完整处理流程：
            CSV 读取 → 加载图像 → 去黑边 → 数据增强 → 返回 Tensor

        Args:
            idx (int): 样本索引（0 到 len(dataset)-1）。

        Returns:
            image (Tensor): 预处理后的图像，形状 (3, 224, 224)。
            label (Tensor): 多标签 one-hot，形状 (num_classes,)，dtype=float32。
            filename (str): 图像文件名，用于 TTA 结果追踪和调试。
        """
        img_id = self.image_ids[idx]    # 图像 ID（字符串）
        label = self.labels[idx]        # 标签数组，形状 (num_classes,)

        # Step 1：从磁盘加载原始图像
        image, filename = self._load_image(img_id)

        # Step 2：去除眼底图像黑色边框
        # 注意：建议离线预处理（提前保存裁剪结果）以加速训练
        # 当前保留在线裁剪是为了兼容不同格式的数据集
        image_np = crop_fundus_image(image)   # PIL → NumPy（裁剪）
        image = Image.fromarray(image_np)     # NumPy → PIL（为后续 transforms 准备）

        # Step 3：应用数据增强（训练时随机增强，测试时确定性变换）
        if self.transform:
            image = self.transform(image)   # PIL → Tensor (3, H, W)，已归一化

        # Step 4：应用标签变换（通常不用，保留接口以便扩展）
        if self.target_transform:
            label = self.target_transform(label)

        # 将 NumPy 标签数组转为 float32 Tensor（BCE/RAL 损失要求 float）
        label = torch.tensor(label, dtype=torch.float32)

        return image, label, filename


# ============================================================
# 数据集构建入口
# ============================================================

def build_dataset(is_train, args):
    """
    根据 args.dataset 参数选择并构建对应的数据集对象。

    在 train.py 中的典型调用：
        dataset_train = build_dataset(is_train='train', args=args)
        dataset_val   = build_dataset(is_train='val',   args=args)
        dataset_test  = build_dataset(is_train='test',  args=args)

    Args:
        is_train (str): 'train'、'val' 或 'test'，决定：
                        1. 加载哪个 CSV 文件（train.csv / val.csv / test.csv）
                        2. 使用哪种数据增强（训练用随机增强，其余用确定性变换）
        args: 包含 args.dataset（数据集名称）和 args.data_path（根目录）等。

    Returns:
        dataset (BaseRetinaDataset): 可直接传入 DataLoader 的数据集对象。
    """
    # 先构建对应的图像变换流水线（训练/验证/测试各不相同）
    transform = build_transform(is_train, args)

    if args.dataset in ['MuReD', 'ODIR', 'ADAM']:
        dataset = BaseRetinaDataset(
            root=args.data_path,
            mode=is_train,
            dataset_name=args.dataset,
            transform=transform
        )
        return dataset
    else:
        raise NotImplementedError(
            f"数据集 '{args.dataset}' 不支持。\n"
            f"请在 config.py 的 DATASET_CONFIGS 中添加该数据集的配置，"
            f"并在 build_dataset 中添加对应的 elif 分支。"
        )


# ============================================================
# 兼容性包装函数（供旧代码调用）
# ============================================================

def build_ODIR_dataset(is_train, args):
    """ODIR 数据集的兼容性包装，等效于 build_dataset（args.dataset='ODIR'）。"""
    args.dataset = 'ODIR'
    return build_dataset(is_train, args)


def build_MESSDIOR2_dataset(is_train, args):
    """Messidor/ADAM 数据集的兼容性包装，等效于 build_dataset（args.dataset='ADAM'）。"""
    args.dataset = 'ADAM'
    return build_dataset(is_train, args)
