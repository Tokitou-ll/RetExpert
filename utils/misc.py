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

# utils/misc.py
#
# 训练基础设施工具集，包含：
#   - SmoothedValue：滑动窗口平滑的数值追踪器（用于显示训练进度）
#   - MetricLogger：多指标日志记录器（在训练循环中打印进度条）
#   - 分布式训练工具函数：init_distributed_mode、get_rank 等
#   - NativeScalerWithGradNormCount：AMP 混合精度梯度缩放器
#   - save_model / load_model：模型 checkpoint 保存与加载

import builtins
import datetime
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import torch
import torch.distributed as dist
from math import inf  # 正无穷（替代 PyTorch 已移除的 torch._six.inf）


class SmoothedValue(object):
    """
    对一系列数值进行滑动窗口平滑，方便显示稳定的训练指标。

    问题背景：
    每个 batch 的 loss 值波动很大（噪声高），直接显示瞬时值难以判断趋势。
    SmoothedValue 维护一个固定大小的队列（deque），计算窗口内的中值和均值，
    使显示出来的值更平滑，便于判断训练是否收敛。

    同时维护全局累积统计（total / count），用于计算整个 epoch 的平均值。

    Args:
        window_size (int): 滑动窗口大小，默认 20（平滑最近 20 个 batch）。
        fmt (str): 打印格式字符串，默认显示中值（当前窗口）和全局均值。
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


class MetricLogger(object):
    """
    多指标日志记录器，在训练循环中实时打印格式化进度信息。

    使用示例（在 train_one_epoch 中）：
        logger = MetricLogger(delimiter="  ")
        logger.add_meter('lr', SmoothedValue(window_size=1))
        for batch in logger.log_every(data_loader, print_freq=20, header='Epoch: [0]'):
            ...
            logger.update(loss=loss_value, lr=current_lr)
        # 打印类似：
        # Epoch: [0]  [20/176]  eta: 0:01:30  loss: 133.45 (132.89)  lr: 0.000234

    delimiter：各指标之间的分隔符。
    """
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)  # 每个指标对应一个 SmoothedValue
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0 or i == len(iterable) - 1:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        force = force or (get_world_size() > 8)
        if is_master or force:
            now = datetime.datetime.now().time()
            builtin_print('[{}] '.format(now), end='')  # print with time stamp
            builtin_print(*args, **kwargs)

    builtins.print = print


def is_dist_avail_and_initialized():
    """检查分布式训练是否可用且已初始化（单卡时返回 False）。"""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """获取总进程数（单卡=1，双卡=2）。用于计算有效批大小和分布式平均。"""
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """获取当前进程的 rank（单卡=0，多卡=0,1,2,...）。rank 0 是主进程。"""
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    """判断当前是否是主进程（rank 0）。日志写入、模型保存只在主进程执行。"""
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    """只在主进程（rank 0）执行 torch.save，避免多进程写入同一文件冲突。"""
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed_mode(args):
    """
    初始化分布式训练环境。

    支持三种启动方式：
    1. ITP 环境（微软内部）：从 OMPI 环境变量读取配置
    2. torchrun 启动：从 RANK/WORLD_SIZE/LOCAL_RANK 环境变量读取配置（推荐）
    3. SLURM 集群：从 SLURM_PROCID 读取
    4. 单卡（无分布式环境变量）：args.distributed=False

    配置完成后：
    - args.distributed = True/False
    - args.rank：当前进程全局编号
    - args.gpu：当前进程使用的 GPU 编号
    - args.world_size：总进程数
    """
    if args.dist_on_itp:
        args.rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
        args.world_size = int(os.environ['OMPI_COMM_WORLD_SIZE'])
        args.gpu = int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])
        args.dist_url = "tcp://%s:%s" % (os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'])
        os.environ['LOCAL_RANK'] = str(args.gpu)
        os.environ['RANK'] = str(args.rank)
        os.environ['WORLD_SIZE'] = str(args.world_size)
        # ["RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK"]
    elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        args.rank = int(os.environ['SLURM_PROCID'])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        setup_for_distributed(is_master=True)  # hack
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)
    args.dist_backend = 'nccl'
    print('| distributed init (rank {}): {}, gpu {}'.format(
        args.rank, args.dist_url, args.gpu), flush=True)
    torch.distributed.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                         world_size=args.world_size, rank=args.rank)
    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)


class NativeScalerWithGradNormCount:
    """
    AMP（自动混合精度）梯度缩放器，同时追踪梯度范数。

    为什么需要梯度缩放（GradScaler）：
    AMP 使用 fp16 进行前向传播（速度快、显存少），但 fp16 的数值范围较小。
    损失值很小时，对应的 fp16 梯度可能下溢（变为 0），导致参数无法更新。
    解决方案：将 loss 乘以一个大的缩放因子（scale factor），使梯度不下溢；
    在更新参数前，先将梯度除以缩放因子（unscale），还原到正确量级。
    GradScaler 自动管理这个缩放因子（遇到 NaN/Inf 梯度时自动缩小）。

    使用方式（在 train_one_epoch 中）：
        loss_scaler = NativeScalerWithGradNormCount()
        with torch.amp.autocast('cuda'):
            loss = model(x)
        loss_scaler(loss, optimizer, update_grad=True)  # 反向传播 + 参数更新
    """
    state_dict_key = "amp_scaler"  # checkpoint 中保存/加载 scaler 状态的键名

    def __init__(self):
        # 使用 PyTorch 2.x 的新 API（替代旧的 torch.cuda.amp.GradScaler）
        self._scaler = torch.amp.GradScaler('cuda')

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None,
                 create_graph=False, update_grad=True):
        """
        执行：缩放 loss → 反向传播 → （可选）梯度裁剪 → 参数更新。

        Args:
            loss: 当前 step 的 loss（已除以 accum_iter）。
            optimizer: 优化器。
            clip_grad: 梯度裁剪的最大范数（0 或 None 表示不裁剪）。
            parameters: 模型参数（用于梯度裁剪和范数计算）。
            create_graph: 是否创建二阶计算图（通常 False）。
            update_grad: 是否在本步更新参数（梯度累积时，最后一步才更新）。

        Returns:
            norm: 梯度的 L2 范数（用于监控训练稳定性）。
        """
        # 1. 缩放 loss 并反向传播（fp16 梯度自动缩放）
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                # 先反缩放（将梯度从缩放量级还原），然后裁剪
                self._scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                # 不裁剪，只计算梯度范数（用于监控）
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)
            # 2. 更新参数（跳过含 NaN/Inf 梯度的更新）
            self._scaler.step(optimizer)
            # 3. 更新缩放因子（下次迭代用）
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    """
    计算参数梯度的全局范数（L2 范数或 L∞ 范数）。

    梯度范数用于：
    1. 监控训练稳定性（范数突然增大可能意味着梯度爆炸）
    2. 梯度裁剪前后的对比

    Args:
        parameters: 模型参数迭代器（已 unscale 的梯度）。
        norm_type: 范数类型，2.0=L2 范数（默认），inf=L∞ 范数（最大值）。

    Returns:
        total_norm (Tensor): 所有参数梯度的全局范数标量。
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    # 只计算有梯度的参数（冻结参数的 grad 为 None）
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == inf:
        # L∞ 范数：所有梯度绝对值的最大值
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        # Lp 范数：先计算每个参数张量的范数，再计算这些范数的范数
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
            norm_type
        )
    return total_norm


def save_model(args, epoch, model, model_without_ddp, optimizer, loss_scaler):
    """
    保存模型 checkpoint（只在 val F1 提升时调用）。

    checkpoint 包含：
      - model：模型参数（model_without_ddp 去除 DDP 包装）
      - optimizer：优化器状态（动量、自适应学习率等，用于断点续训）
      - epoch：当前 epoch 编号
      - scaler：AMP 梯度缩放器状态
      - args：训练超参数（方便复现实验）

    所有 checkpoint 统一保存为 checkpoint-best.pth（覆盖旧版），
    只保留 val F1 最高时的模型，节省磁盘空间。
    """
    output_dir = Path(args.output_dir)
    epoch_name = str(epoch)
    if loss_scaler is not None:
        checkpoint_paths = [output_dir / ('checkpoint-best.pth')]
        for checkpoint_path in checkpoint_paths:
            to_save = {
                'model':     model_without_ddp.state_dict(),  # 不含 DDP 的模型参数
                'optimizer': optimizer.state_dict(),           # 优化器状态
                'epoch':     epoch,
                'scaler':    loss_scaler.state_dict(),         # AMP scaler 状态
                'args':      args,                             # 训练配置
            }
            save_on_master(to_save, checkpoint_path)  # 只在主进程保存
    else:
        # DeepSpeed 等框架的保存方式（当前不使用）
        client_state = {'epoch': epoch}
        model.save_checkpoint(save_dir=args.task, tag="checkpoint-best", client_state=client_state)

def save_head_model(args, epoch, model, model_without_ddp, optimizer, loss_scaler):
    output_dir = Path(args.output_dir)
    epoch_name = str(epoch)
    if loss_scaler is not None:
        checkpoint_paths = [args.task+'lr{}_epochs{}_bs{}_checkpoint-linear_classifier-best.pth'.format(args.lr,args.epochs,args.batch_size)]
        for checkpoint_path in checkpoint_paths:
            to_save = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
            }

            save_on_master(to_save, checkpoint_path)
    else:
        client_state = {'epoch': epoch}
        model.save_checkpoint(save_dir=args.task, tag="checkpoint-best", client_state=client_state)


def load_model(args, model_without_ddp, optimizer, loss_scaler):
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        print("Resume checkpoint %s" % args.resume)
        if 'optimizer' in checkpoint and 'epoch' in checkpoint and not (hasattr(args, 'eval') and args.eval):
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("With optim & sched!")


def all_reduce_mean(x):
    world_size = get_world_size()
    if world_size > 1:
        x_reduce = torch.tensor(x).cuda()
        dist.all_reduce(x_reduce)
        x_reduce /= world_size
        return x_reduce.item()
    else:
        return x
    
