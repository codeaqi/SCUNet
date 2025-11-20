# coding: utf-8
import os
import math
import random
import argparse
import logging
from collections import OrderedDict
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from utils import utils_logger as logger_utils
from utils import utils_image as util
from models.network_scunet import SCUNet


# 简单的数据集，训练时随机裁剪并做增广，返回干净图张量
class ImageDataset(Dataset):
    def __init__(self, dataroot, patch_size=128, augment=True):
        self.paths = util.get_image_paths(dataroot)
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = util.imread_uint(self.paths[idx], n_channels=3)  # HWC uint8
        img = util.uint2single(img)  # float32, 0-1
        h, w = img.shape[:2]
        if h < self.patch_size or w < self.patch_size:
            raise ValueError('图像尺寸小于patch大小，请检查数据')
        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)
        img = img[top:top + self.patch_size, left:left + self.patch_size, :]
        if self.augment:
            mode = random.randint(0, 7)
            img = util.augment_img(img, mode=mode)
        img = util.single2tensor3(img)  # CHW tensor
        return img


def get_noise_sigma(args):
    if args.noise_range is not None:
        low, high = args.noise_range
        return random.uniform(low, high)
    if args.noise_level_list:
        return random.choice(args.noise_level_list)
    return args.noise_level


def add_awgn(x, sigma):
    noise = torch.randn_like(x) * (sigma / 255.0)
    return x + noise


def adjust_learning_rate(optimizer, current_iter, milestones, gamma=0.5):
    if current_iter in milestones:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= gamma


def validate(model, loader, device, sigma):
    model.eval()
    psnr_list = []
    with torch.no_grad():
        for clean in loader:
            clean = clean.to(device)
            noisy = add_awgn(clean, sigma)
            output = model(noisy)
            out_uint = util.tensor2uint(output)
            gt_uint = util.tensor2uint(clean)
            psnr = util.calculate_psnr(out_uint, gt_uint, border=0)
            psnr_list.append(psnr)
    model.train()
    if len(psnr_list) == 0:
        return 0.0
    return float(sum(psnr_list) / len(psnr_list))


def save_checkpoint(model, optimizer, epoch, save_dir, tag):
    util.mkdir(save_dir)
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch
    }
    torch.save(state, os.path.join(save_dir, f'{tag}.pth'))


def build_dataloaders(args):
    train_set = ImageDataset(args.train_dir, patch_size=args.patch_size, augment=True)
    val_set = ImageDataset(args.val_dir, patch_size=args.patch_size, augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    return train_loader, val_loader


def setup_logger(save_dir):
    util.mkdir(save_dir)
    log_path = os.path.join(save_dir, 'train.log')
    logger_name = 'train_scunet_color_gaussian'
    logger_utils.logger_info(logger_name, log_path=log_path)
    return logging.getLogger(logger_name)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, default='datasets/train', help='训练集路径')
    parser.add_argument('--val_dir', type=str, default='datasets/val', help='验证集路径')
    parser.add_argument('--model_dir', type=str, default='experiments/scunet_color_gaussian', help='模型与日志保存目录')
    parser.add_argument('--patch_size', type=int, default=128, help='训练patch大小')
    parser.add_argument('--batch_size', type=int, default=8, help='批大小，论文为24，可按显存调整')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader线程数')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--noise_level', type=int, default=25, help='固定噪声等级，单位：sigma')
    parser.add_argument('--noise_level_list', type=int, nargs='*', default=None, help='可选：多噪声等级列表，训练时随机选择')
    # 若按论文多噪声训练：--noise_level_list 15 25 50 或 --noise_range 5 50
    parser.add_argument('--noise_range', type=float, nargs=2, default=None, help='可选：噪声范围[min max]，训练时均匀采样')
    parser.add_argument('--lr', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--milestones', type=int, nargs='*',
                        default=[200000, 400000, 600000, 800000, 1000000],
                        help='迭代里程碑，学习率衰减0.5')
    parser.add_argument('--save_every', type=int, default=5, help='每多少轮保存一次ckpt')
    parser.add_argument('--val_every', type=int, default=5, help='每多少轮验证一次')
    parser.add_argument('--seed', type=int, default=123, help='随机种子')
    return parser.parse_args()


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_random_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader = build_dataloaders(args)

    model = SCUNet(in_nc=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    criterion = nn.L1Loss()

    save_dir = args.model_dir
    logger = setup_logger(save_dir)
    logger.info(f'使用设备: {device}')
    logger.info(f'训练样本数: {len(train_loader.dataset)}, 验证样本数: {len(val_loader.dataset)}')
    logger.info(f'噪声设置: 固定sigma={args.noise_level}, 噪声列表={args.noise_level_list}, 噪声范围={args.noise_range}')

    total_iters = args.epochs * len(train_loader)
    best_psnr = 0.0
    global_iter = 0

    for epoch in range(1, args.epochs + 1):
        for batch_idx, clean in enumerate(train_loader, start=1):
            global_iter += 1
            clean = clean.to(device)
            sigma = get_noise_sigma(args)
            noisy = add_awgn(clean, sigma)

            optimizer.zero_grad()
            output = model(noisy)
            loss = criterion(output, clean)
            loss.backward()
            optimizer.step()
            adjust_learning_rate(optimizer, global_iter, args.milestones, gamma=0.5)

            if global_iter % 100 == 0 or batch_idx == 1:
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f'Epoch {epoch}/{args.epochs} Iter {batch_idx}/{len(train_loader)} '
                            f'IterGlobal {global_iter}/{total_iters} '
                            f'Loss {loss.item():.6f} LR {current_lr:.6e} Sigma {sigma}')

        if epoch % args.val_every == 0:
            val_psnr = validate(model, val_loader, device, args.noise_level)
            logger.info(f'验证 Epoch {epoch}: PSNR {val_psnr:.4f}dB')
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint(model, optimizer, epoch, save_dir, 'best')
                logger.info(f'保存最佳模型，PSNR {best_psnr:.4f}dB')

        if epoch % args.save_every == 0:
            save_checkpoint(model, optimizer, epoch, save_dir, f'epoch_{epoch}')

    save_checkpoint(model, optimizer, args.epochs, save_dir, 'latest')
    logger.info('训练完成')


if __name__ == '__main__':
    main()
