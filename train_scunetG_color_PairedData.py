# coding: utf-8
"""
SCUNetG 配对数据去噪训练脚本（感知质量增强版本）
使用GAN + Perceptual Loss训练，以获得更好的视觉质量

使用方法:
    python train_scunetG_color_PairedData.py --config config/train_scunetG_pairedData_color_real_Gan_Fine-Tunning.yaml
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
from utils.utils_loss import VGGPerceptualLoss, UNetDiscriminatorSN, GANLoss, LPIPSLoss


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


def validate(model, val_loader, device, lpips_metric, logger):
    """在验证集上计算PSNR和LPIPS

    Args:
        model: 模型
        val_loader: 验证数据加载器
        device: 设备
        lpips_metric: LPIPS评估器
        logger: 日志记录器

    Returns:
        (平均PSNR值, 平均LPIPS值)
    """
    model.eval()
    psnr_list = []
    lpips_list = []

    with torch.no_grad():
        for gt, noisy in val_loader:
            gt = gt.to(device)
            noisy = noisy.to(device)
            output = model(noisy)

            # 计算PSNR（转换为uint8）
            out_img = util.tensor2uint(output)
            gt_img = util.tensor2uint(gt)
            psnr = util.calculate_psnr(out_img, gt_img, border=0)
            psnr_list.append(psnr)

            # 计算LPIPS（保持float32，范围0-1）
            if lpips_metric is not None:
                lpips_val = lpips_metric(output, gt)
                lpips_list.append(lpips_val.item())

    model.train()

    # 计算平均值
    avg_psnr = sum(psnr_list) / len(psnr_list) if len(psnr_list) > 0 else 0.0
    avg_lpips = sum(lpips_list) / len(lpips_list) if len(lpips_list) > 0 else 0.0

    return avg_psnr, avg_lpips


def save_checkpoint(generator, discriminator, optimizer_G, optimizer_D, current_iter, save_dir, filename):
    """保存训练checkpoint

    Args:
        generator: 生成器模型
        discriminator: 判别器模型
        optimizer_G: 生成器优化器
        optimizer_D: 判别器优化器
        current_iter: 当前迭代次数
        save_dir: 保存目录
        filename: 文件名（不含扩展名）
    """
    util.mkdir(save_dir)
    state = {
        'generator': generator.state_dict(),
        'discriminator': discriminator.state_dict(),
        'optimizer_G': optimizer_G.state_dict(),
        'optimizer_D': optimizer_D.state_dict(),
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
                        default='config/train_scunetG_pairedData_color_real_Gan_Fine-Tunning.yaml',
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
    # 创建生成器和判别器
    # =========================================================================
    # 生成器（SCUNet）
    model_config = config['model']
    generator = SCUNet(
        in_nc=model_config['in_nc'],
        config=model_config['config'],
        dim=model_config['dim']
    )
    generator = generator.to(device)

    # 判别器（UNet Discriminator）
    discriminator_config = config['discriminator']
    discriminator = UNetDiscriminatorSN(
        num_in_ch=discriminator_config['num_in_ch'],
        num_feat=discriminator_config['num_feat'],
        skip_connection=discriminator_config['skip_connection']
    )
    discriminator = discriminator.to(device)

    # =========================================================================
    # 创建损失函数
    # =========================================================================
    # L1损失
    criterion_l1 = nn.L1Loss()

    # VGG感知损失
    criterion_perceptual = VGGPerceptualLoss().to(device)

    # GAN损失
    gan_config = config['gan']
    criterion_gan = GANLoss(
        gan_type=gan_config['gan_type'],
        real_label_val=gan_config['real_label_val'],
        fake_label_val=gan_config['fake_label_val']
    ).to(device)

    # LPIPS评估器（用于验证）
    try:
        lpips_metric = LPIPSLoss(net='alex').to(device)
    except ImportError:
        logger.warning('LPIPS not installed. Perceptual validation will be skipped.')
        lpips_metric = None

    # 损失权重
    loss_weights = gan_config['loss_weights']
    lambda_l1 = loss_weights['l1']
    lambda_perceptual = loss_weights['perceptual']
    lambda_gan = loss_weights['gan']

    # =========================================================================
    # 创建优化器（生成器和判别器使用不同的优化器）
    # =========================================================================
    optimizer_G = torch.optim.Adam(
        generator.parameters(),
        lr=config['lr_generator'],
        betas=tuple(config['betas'])
    )

    optimizer_D = torch.optim.Adam(
        discriminator.parameters(),
        lr=config['lr_discriminator'],
        betas=tuple(config['betas'])
    )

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
    logger.info('SCUNetG 配对数据去噪训练（GAN + Perceptual Loss）')
    logger.info('=' * 60)
    logger.info('设备: {}'.format(device))
    logger.info('训练样本数: {}'.format(len(train_dataset)))
    logger.info('验证样本数: {}'.format(len(val_dataset)))
    logger.info('生成器配置: in_nc={}, config={}, dim={}'.format(
        model_config['in_nc'], model_config['config'], model_config['dim']))
    logger.info('判别器配置: in_ch={}, num_feat={}, skip={}'.format(
        discriminator_config['num_in_ch'], discriminator_config['num_feat'],
        discriminator_config['skip_connection']))
    logger.info('Batch size: {}'.format(config['batch_size']))
    logger.info('Patch size: {}'.format(config['patch_size']))
    logger.info('生成器学习率: {:.6e}'.format(config['lr_generator']))
    logger.info('判别器学习率: {:.6e}'.format(config['lr_discriminator']))
    logger.info('总迭代次数: {}'.format(config['total_iters']))
    logger.info('学习率衰减节点: {}'.format(config['milestones']))
    logger.info('损失权重 - L1: {}, Perceptual: {}, GAN: {}'.format(
        lambda_l1, lambda_perceptual, lambda_gan))

    # 计算模型参数量
    num_params_G = sum(p.numel() for p in generator.parameters())
    num_params_D = sum(p.numel() for p in discriminator.parameters())
    logger.info('生成器参数量: {:.2f}M'.format(num_params_G / 1e6))
    logger.info('判别器参数量: {:.2f}M'.format(num_params_D / 1e6))
    logger.info('=' * 60)

    # =========================================================================
    # 加载预训练生成器模型（只加载生成器权重，判别器从头训练）
    # =========================================================================
    if config.get('pretrained') is not None:
        pretrained_path = config['pretrained']
        pretrained_dict = torch.load(pretrained_path, map_location=device)

        # 尝试各种可能的key
        if 'generator' in pretrained_dict:
            generator.load_state_dict(pretrained_dict['generator'])
        elif 'model' in pretrained_dict:
            generator.load_state_dict(pretrained_dict['model'])
        else:
            generator.load_state_dict(pretrained_dict)

        logger.info('加载预训练生成器: {}'.format(pretrained_path))
        logger.info('判别器从头开始训练')

    # =========================================================================
    # 恢复训练（如果指定了checkpoint，会覆盖预训练模型）
    # =========================================================================
    start_iter = 0
    if config['resume'] is not None:
        checkpoint = torch.load(config['resume'], map_location=device)
        generator.load_state_dict(checkpoint['generator'])
        discriminator.load_state_dict(checkpoint['discriminator'])
        optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        optimizer_D.load_state_dict(checkpoint['optimizer_D'])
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

    # 设置训练模式
    generator.train()
    discriminator.train()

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

            # =================================================================
            # (1) 训练判别器：最大化 log(D(real)) + log(1 - D(fake))
            # =================================================================
            optimizer_D.zero_grad()

            # 真实样本：输入GT图像
            pred_real = discriminator(gt)
            loss_D_real = criterion_gan(pred_real, True)

            # 假样本：输入生成器输出（detach避免梯度传到生成器）
            with torch.no_grad():
                fake = generator(noisy)
            pred_fake = discriminator(fake.detach())
            loss_D_fake = criterion_gan(pred_fake, False)

            # 判别器总损失
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward()
            optimizer_D.step()

            # =================================================================
            # (2) 训练生成器：最小化 L1 + Perceptual + GAN Loss
            # =================================================================
            optimizer_G.zero_grad()

            # 生成器前向传播
            fake = generator(noisy)

            # (a) L1 Loss
            loss_l1 = criterion_l1(fake, gt)

            # (b) VGG Perceptual Loss
            loss_perceptual = criterion_perceptual(fake, gt)

            # (c) GAN Loss（欺骗判别器）
            pred_fake = discriminator(fake)
            loss_gan = criterion_gan(pred_fake, True)

            # 生成器总损失（加权组合）
            loss_G = lambda_l1 * loss_l1 + \
                     lambda_perceptual * loss_perceptual + \
                     lambda_gan * loss_gan

            loss_G.backward()
            optimizer_G.step()

            # =================================================================
            # 学习率衰减
            # =================================================================
            if current_iter in milestones:
                for param_group in optimizer_G.param_groups:
                    param_group['lr'] *= gamma
                for param_group in optimizer_D.param_groups:
                    param_group['lr'] *= gamma
                logger.info('迭代 {}: 学习率衰减 - G_LR={:.6e}, D_LR={:.6e}'.format(
                    current_iter,
                    optimizer_G.param_groups[0]['lr'],
                    optimizer_D.param_groups[0]['lr']))

            # =================================================================
            # 打印日志
            # =================================================================
            if current_iter % log_every == 0:
                current_lr_G = optimizer_G.param_groups[0]['lr']
                current_lr_D = optimizer_D.param_groups[0]['lr']

                # 计算当次迭代耗时
                iter_time = time.time() - iter_start_time

                # 计算预计结束时间
                elapsed_time = time.time() - train_start_time
                iters_done = current_iter - start_iter
                if iters_done > 0:
                    time_per_iter = elapsed_time / iters_done
                    iters_left = total_iters - current_iter
                    time_left = time_per_iter * iters_left
                    eta = datetime.now() + timedelta(seconds=time_left)
                    eta_str = eta.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    eta_str = '计算中...'

                logger.info('Iter [{}/{}] Loss_G: {:.4f} (L1: {:.4f}, Perc: {:.4f}, GAN: {:.4f}) '
                            'Loss_D: {:.4f} LR_G: {:.2e} LR_D: {:.2e} Time: {:.2f}s ETA: {}'.format(
                    current_iter, total_iters,
                    loss_G.item(), loss_l1.item(), loss_perceptual.item(), loss_gan.item(),
                    loss_D.item(), current_lr_G, current_lr_D, iter_time, eta_str))

            # =================================================================
            # 验证
            # =================================================================
            if current_iter % val_every == 0:
                val_psnr, val_lpips = validate(generator, val_loader, device, lpips_metric, logger)
                if lpips_metric is not None:
                    logger.info('验证 Iter {}: PSNR = {:.4f} dB, LPIPS = {:.4f}'.format(
                        current_iter, val_psnr, val_lpips))
                else:
                    logger.info('验证 Iter {}: PSNR = {:.4f} dB'.format(
                        current_iter, val_psnr))

                # 保存最佳模型（基于PSNR）
                if val_psnr > best_psnr:
                    best_psnr = val_psnr
                    save_checkpoint(generator, discriminator, optimizer_G, optimizer_D,
                                    current_iter, save_dir, 'best')
                    logger.info('保存最佳模型，PSNR = {:.4f} dB'.format(best_psnr))

            # =================================================================
            # 定期保存checkpoint
            # =================================================================
            if current_iter % save_every == 0:
                save_checkpoint(generator, discriminator, optimizer_G, optimizer_D,
                                current_iter, save_dir, 'iter_{}'.format(current_iter))
                logger.info('保存checkpoint: iter_{}.pth'.format(current_iter))

    # 保存最终模型
    save_checkpoint(generator, discriminator, optimizer_G, optimizer_D,
                    current_iter, save_dir, 'latest')
    logger.info('=' * 60)
    logger.info('训练完成！')
    logger.info('最佳PSNR: {:.4f} dB'.format(best_psnr))
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
