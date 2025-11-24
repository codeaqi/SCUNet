# coding: utf-8
"""
SCUNet 配对数据去噪训练脚本
使用已有的gt和input配对数据进行训练

使用方法:
    python train_scunet_color_PairedData.py --config config/train_scunet_pairedData_color.yaml
"""

import os
import random
import argparse
import logging
import time
from datetime import datetime, timedelta

import yaml
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from utils import utils_logger as logger_utils
from utils import utils_image as util
from models.network_scunet import SCUNet


# =============================================================================
# 数据集类
# =============================================================================
class PairedDataset(Dataset):
    """配对数据集，加载gt和对应的input图像，随机裁剪并做数据增广"""

    def __init__(self, dataroot, patch_size, augment=True):
        """
        Args:
            dataroot: 数据根目录，如 datasets_gq/train
            patch_size: 裁剪尺寸
            augment: 是否做数据增广
        """
        self.patch_size = patch_size
        self.augment = augment
        # 存储所有 (gt_path, input_path) 配对
        self.pairs = []

        # 扫描数据目录，建立配对列表
        self._scan_dataset(dataroot)

    def _scan_dataset(self, dataroot):
        """扫描数据目录，建立gt和input的配对关系"""
        # 遍历所有亮度分组文件夹（如 gq_0.1_to_1_lux, gq_1_to_max_lux）
        for lux_group in os.listdir(dataroot):
            lux_path = os.path.join(dataroot, lux_group)
            if not os.path.isdir(lux_path):
                continue

            # gt文件夹路径
            gt_base = os.path.join(lux_path, 'gt_15')
            # input文件夹路径
            input_base = os.path.join(lux_path, 'input')

            if not os.path.exists(gt_base) or not os.path.exists(input_base):
                continue

            # 遍历所有场景文件夹
            for scene_name in os.listdir(gt_base):
                gt_scene_path = os.path.join(gt_base, scene_name)
                input_scene_path = os.path.join(input_base, scene_name)

                if not os.path.isdir(gt_scene_path) or not os.path.isdir(input_scene_path):
                    continue

                # gt图像路径
                gt_img_path = os.path.join(gt_scene_path, 'gt.jpg')
                if not os.path.exists(gt_img_path):
                    continue

                # 获取该场景下所有input图像
                input_imgs = [f for f in os.listdir(input_scene_path)
                              if f.endswith(('.jpg', '.png', '.bmp'))]

                # 为每个input图像创建一个配对
                for input_name in input_imgs:
                    input_img_path = os.path.join(input_scene_path, input_name)
                    self.pairs.append((gt_img_path, input_img_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        gt_path, input_path = self.pairs[idx]

        # 读取gt和input图像
        gt_img = util.imread_uint(gt_path, n_channels=3)
        input_img = util.imread_uint(input_path, n_channels=3)

        # 转换为float32，范围0-1
        gt_img = util.uint2single(gt_img)
        input_img = util.uint2single(input_img)

        # 随机裁剪（gt和input使用相同的裁剪位置）
        h, w = gt_img.shape[:2]
        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)
        gt_img = gt_img[top:top + self.patch_size, left:left + self.patch_size, :]
        input_img = input_img[top:top + self.patch_size, left:left + self.patch_size, :]

        # 数据增广：随机翻转和旋转（gt和input使用相同的增广方式）
        if self.augment:
            mode = random.randint(0, 7)
            gt_img = util.augment_img(gt_img, mode=mode)
            input_img = util.augment_img(input_img, mode=mode)

        # 转换为CHW格式的tensor
        gt_tensor = util.single2tensor3(gt_img)
        input_tensor = util.single2tensor3(input_img)

        return gt_tensor, input_tensor


class PairedValDataset(Dataset):
    """配对验证数据集，每个场景随机选择指定数量的配对，使用完整图像"""

    def __init__(self, dataroot, num_pairs_per_scene=4):
        """
        Args:
            dataroot: 数据根目录，如 datasets_gq/val
            num_pairs_per_scene: 每个场景随机选择的配对数量
        """
        self.pairs = []

        # 扫描数据目录
        self._scan_dataset(dataroot, num_pairs_per_scene)

    def _scan_dataset(self, dataroot, num_pairs_per_scene):
        """扫描数据目录，每个场景随机选择指定数量的配对"""
        # 遍历所有亮度分组文件夹
        for lux_group in os.listdir(dataroot):
            lux_path = os.path.join(dataroot, lux_group)
            if not os.path.isdir(lux_path):
                continue

            gt_base = os.path.join(lux_path, 'gt_15')
            input_base = os.path.join(lux_path, 'input')

            if not os.path.exists(gt_base) or not os.path.exists(input_base):
                continue

            # 遍历所有场景文件夹
            for scene_name in os.listdir(gt_base):
                gt_scene_path = os.path.join(gt_base, scene_name)
                input_scene_path = os.path.join(input_base, scene_name)

                if not os.path.isdir(gt_scene_path) or not os.path.isdir(input_scene_path):
                    continue

                gt_img_path = os.path.join(gt_scene_path, 'gt.jpg')
                if not os.path.exists(gt_img_path):
                    continue

                # 获取该场景下所有input图像
                input_imgs = [f for f in os.listdir(input_scene_path)
                              if f.endswith(('.jpg', '.png', '.bmp'))]

                # 随机选择指定数量的input
                if len(input_imgs) > num_pairs_per_scene:
                    selected_inputs = random.sample(input_imgs, num_pairs_per_scene)
                else:
                    selected_inputs = input_imgs

                # 添加配对
                for input_name in selected_inputs:
                    input_img_path = os.path.join(input_scene_path, input_name)
                    self.pairs.append((gt_img_path, input_img_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        gt_path, input_path = self.pairs[idx]

        # 读取gt和input图像
        gt_img = util.imread_uint(gt_path, n_channels=3)
        input_img = util.imread_uint(input_path, n_channels=3)

        # 转换为float32，范围0-1
        gt_img = util.uint2single(gt_img)
        input_img = util.uint2single(input_img)

        # 转换为CHW格式的tensor
        gt_tensor = util.single2tensor3(gt_img)
        input_tensor = util.single2tensor3(input_img)

        return gt_tensor, input_tensor


# =============================================================================
# 工具函数
# =============================================================================
def load_config(config_path):
    """从yaml文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def set_random_seed(seed):
    """设置随机种子，保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate(model, val_loader, device, logger):
    """在验证集上计算PSNR

    Args:
        model: 模型
        val_loader: 验证数据加载器
        device: 设备
        logger: 日志记录器

    Returns:
        平均PSNR值
    """
    model.eval()
    psnr_list = []

    with torch.no_grad():
        for gt, noisy in val_loader:
            gt = gt.to(device)
            noisy = noisy.to(device)
            output = model(noisy)

            # 转换为uint8计算PSNR
            out_img = util.tensor2uint(output)
            gt_img = util.tensor2uint(gt)
            psnr = util.calculate_psnr(out_img, gt_img, border=0)
            psnr_list.append(psnr)

    model.train()

    # 计算平均PSNR
    if len(psnr_list) == 0:
        return 0.0
    avg_psnr = sum(psnr_list) / len(psnr_list)
    return avg_psnr


def save_checkpoint(model, optimizer, current_iter, save_dir, filename):
    """保存训练checkpoint

    Args:
        model: 模型
        optimizer: 优化器
        current_iter: 当前迭代次数
        save_dir: 保存目录
        filename: 文件名（不含扩展名）
    """
    util.mkdir(save_dir)
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iter': current_iter
    }
    save_path = os.path.join(save_dir, filename + '.pth')
    torch.save(state, save_path)


# =============================================================================
# 主训练函数
# =============================================================================
def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default='config/train_scunet_pairedData_color.yaml',
                        help='配置文件路径')
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 设置随机种子
    set_random_seed(config['seed'])

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # =========================================================================
    # 创建数据加载器
    # =========================================================================
    train_dataset = PairedDataset(
        config['train_dir'],
        config['patch_size'],
        augment=True
    )
    # 验证集：每个场景随机选择4对，使用完整图像
    val_dataset = PairedValDataset(
        config['val_dir'],
        num_pairs_per_scene=config['val_pairs_per_scene']
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        persistent_workers=config['persistent_workers'],
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        persistent_workers=config['persistent_workers']
    )

    # =========================================================================
    # 创建模型（使用论文参数）
    # =========================================================================
    model_config = config['model']
    model = SCUNet(
        in_nc=model_config['in_nc'],
        config=model_config['config'],
        dim=model_config['dim']
    )
    model = model.to(device)

    # =========================================================================
    # 创建优化器
    # =========================================================================
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['lr'],
        betas=tuple(config['betas'])
    )

    # 损失函数
    criterion = nn.L1Loss()

    # =========================================================================
    # 设置日志
    # =========================================================================
    save_dir = config['save_dir']
    util.mkdir(save_dir)
    log_path = os.path.join(save_dir, 'train.log')
    logger_utils.logger_info('train', log_path=log_path)
    logger = logging.getLogger('train')

    # 打印训练信息
    logger.info('=' * 60)
    logger.info('SCUNet 配对数据去噪训练')
    logger.info('=' * 60)
    logger.info('设备: {}'.format(device))
    logger.info('训练样本数: {}'.format(len(train_dataset)))
    logger.info('验证样本数: {}'.format(len(val_dataset)))
    logger.info('模型配置: in_nc={}, config={}, dim={}'.format(
        model_config['in_nc'], model_config['config'], model_config['dim']))
    logger.info('Batch size: {}'.format(config['batch_size']))
    logger.info('Patch size: {}'.format(config['patch_size']))
    logger.info('初始学习率: {}'.format(config['lr']))
    logger.info('总迭代次数: {}'.format(config['total_iters']))
    logger.info('学习率衰减节点: {}'.format(config['milestones']))

    # 计算模型参数量
    num_params = sum(p.numel() for p in model.parameters())
    logger.info('模型参数量: {:.2f}M'.format(num_params / 1e6))
    logger.info('=' * 60)

    # =========================================================================
    # 加载预训练模型（只加载模型权重，用于微调）
    # =========================================================================
    if config.get('pretrained') is not None:
        pretrained_path = config['pretrained']
        pretrained_dict = torch.load(pretrained_path)
        # 预训练模型可能直接是state_dict，也可能包含在checkpoint中
        if 'model' in pretrained_dict:
            model.load_state_dict(pretrained_dict['model'])
        else:
            model.load_state_dict(pretrained_dict)
        logger.info('加载预训练模型: {}'.format(pretrained_path))

    # =========================================================================
    # 恢复训练（如果指定了checkpoint，会覆盖预训练模型）
    # =========================================================================
    start_iter = 0
    if config['resume'] is not None:
        checkpoint = torch.load(config['resume'])
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_iter = checkpoint['iter']
        logger.info('从迭代 {} 恢复训练'.format(start_iter))

    # =========================================================================
    # 训练循环
    # =========================================================================
    # 训练参数
    total_iters = config['total_iters']
    milestones = config['milestones']
    gamma = config['gamma']
    save_every = config['save_every']
    val_every = config['val_every']
    log_every = config['log_every']

    # 记录最佳PSNR
    best_psnr = 0.0

    # 当前迭代计数
    current_iter = start_iter

    # 记录训练开始时间
    train_start_time = time.time()

    # 创建无限数据迭代器
    # 因为训练是基于迭代次数，可能需要多次遍历数据集
    model.train()

    while current_iter < total_iters:
        for gt, noisy in train_loader:
            # 记录迭代开始时间
            iter_start_time = time.time()

            current_iter += 1

            # 检查是否达到总迭代次数
            if current_iter > total_iters:
                break

            # 将数据移到GPU
            gt = gt.to(device)
            noisy = noisy.to(device)

            # 前向传播
            optimizer.zero_grad()
            output = model(noisy)
            loss = criterion(output, gt)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 学习率衰减
            if current_iter in milestones:
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= gamma
                logger.info('迭代 {}: 学习率衰减到 {:.6e}'.format(
                    current_iter, optimizer.param_groups[0]['lr']))

            # 打印日志
            if current_iter % log_every == 0:
                current_lr = optimizer.param_groups[0]['lr']

                # 计算当次迭代耗时
                iter_time = time.time() - iter_start_time

                # 计算预计结束时间
                elapsed_time = time.time() - train_start_time
                iters_done = current_iter - start_iter
                if iters_done > 0:
                    # 计算每次迭代的平均时间
                    time_per_iter = elapsed_time / iters_done
                    # 计算剩余迭代次数
                    iters_left = total_iters - current_iter
                    # 计算剩余时间（秒）
                    time_left = time_per_iter * iters_left
                    # 计算预计结束时间
                    eta = datetime.now() + timedelta(seconds=time_left)
                    eta_str = eta.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    eta_str = '计算中...'

                logger.info('Iter [{}/{}] Loss: {:.6f} LR: {:.6e} Time: {:.3f}s ETA: {}'.format(
                    current_iter, total_iters, loss.item(), current_lr, iter_time, eta_str))

            # 验证
            if current_iter % val_every == 0:
                val_psnr = validate(model, val_loader, device, logger)
                logger.info('验证 Iter {}: PSNR = {:.4f} dB'.format(
                    current_iter, val_psnr))

                # 保存最佳模型
                if val_psnr > best_psnr:
                    best_psnr = val_psnr
                    save_checkpoint(model, optimizer, current_iter,
                                    save_dir, 'best')
                    logger.info('保存最佳模型，PSNR = {:.4f} dB'.format(best_psnr))

            # 定期保存checkpoint
            if current_iter % save_every == 0:
                save_checkpoint(model, optimizer, current_iter,
                                save_dir, 'iter_{}'.format(current_iter))
                logger.info('保存checkpoint: iter_{}.pth'.format(current_iter))

    # 保存最终模型
    save_checkpoint(model, optimizer, current_iter, save_dir, 'latest')
    logger.info('=' * 60)
    logger.info('训练完成！')
    logger.info('最佳PSNR: {:.4f} dB'.format(best_psnr))
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
