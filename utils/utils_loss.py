# coding: utf-8
"""
损失函数模块
用于SCUNetG训练，包含：
1. VGGPerceptualLoss - VGG感知损失
2. UNetDiscriminatorSN - UNet判别器（带Spectral Normalization）
3. GANLoss - GAN损失（Vanilla GAN）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# =============================================================================
# VGG Perceptual Loss
# =============================================================================
class VGGPerceptualLoss(nn.Module):
    """
    VGG感知损失
    使用预训练的VGG19提取特征，计算5个卷积层的感知损失

    参考：
    - ESRGAN: https://arxiv.org/abs/1809.00219
    - Real-ESRGAN: https://arxiv.org/abs/2107.10833

    使用的层：conv1_2, conv2_2, conv3_4, conv4_4, conv5_4
    """

    def __init__(self, layer_weights=None, use_input_norm=True):
        """
        Args:
            layer_weights: 各层的权重，默认为 [0.1, 0.1, 1.0, 1.0, 1.0]
            use_input_norm: 是否对输入进行ImageNet归一化
        """
        super(VGGPerceptualLoss, self).__init__()

        # 加载预训练的VGG19
        vgg = models.vgg19(pretrained=True)

        # 提取特征层
        # VGG19的结构：features包含所有卷积层
        # conv1_2: features[3]  (after ReLU)
        # conv2_2: features[8]  (after ReLU)
        # conv3_4: features[17] (after ReLU)
        # conv4_4: features[26] (after ReLU)
        # conv5_4: features[35] (after ReLU)

        self.layer_name_list = ['conv1_2', 'conv2_2', 'conv3_4', 'conv4_4', 'conv5_4']
        self.layer_idx_list = [3, 8, 17, 26, 35]

        # 默认权重：前两层权重较小，后三层权重较大
        if layer_weights is None:
            self.layer_weights = [0.1, 0.1, 1.0, 1.0, 1.0]
        else:
            self.layer_weights = layer_weights

        # 构建特征提取器
        self.vgg_layers = nn.ModuleList()
        prev_idx = 0
        for idx in self.layer_idx_list:
            self.vgg_layers.append(nn.Sequential(*list(vgg.features.children())[prev_idx:idx+1]))
            prev_idx = idx + 1

        # 冻结VGG参数
        for param in self.parameters():
            param.requires_grad = False

        # ImageNet归一化参数
        self.use_input_norm = use_input_norm
        if use_input_norm:
            # ImageNet的mean和std
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer('mean', mean)
            self.register_buffer('std', std)

    def forward(self, x, gt):
        """
        计算感知损失

        Args:
            x: 生成图像，范围 [0, 1], shape (B, 3, H, W)
            gt: 真实图像，范围 [0, 1], shape (B, 3, H, W)

        Returns:
            感知损失值（标量）
        """
        # ImageNet归一化
        if self.use_input_norm:
            x = (x - self.mean) / self.std
            gt = (gt - self.mean) / self.std

        # 计算各层特征损失
        loss = 0.0
        x_feat = x
        gt_feat = gt

        for i, layer in enumerate(self.vgg_layers):
            x_feat = layer(x_feat)
            gt_feat = layer(gt_feat)

            # L1距离
            loss += self.layer_weights[i] * F.l1_loss(x_feat, gt_feat)

        return loss


# =============================================================================
# UNet Discriminator with Spectral Normalization
# =============================================================================
class UNetDiscriminatorSN(nn.Module):
    """
    UNet结构的判别器，使用Spectral Normalization

    参考：
    - Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN

    结构：
    - 下采样路径：3个stride=2的卷积
    - 上采样路径：3个上采样+卷积
    - 跳跃连接：U-Net风格
    """

    def __init__(self, num_in_ch=3, num_feat=64, skip_connection=True):
        """
        Args:
            num_in_ch: 输入通道数（RGB图像为3）
            num_feat: 基础特征通道数
            skip_connection: 是否使用跳跃连接
        """
        super(UNetDiscriminatorSN, self).__init__()
        self.skip_connection = skip_connection

        # 第一层卷积（不使用归一化）
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, kernel_size=3, stride=1, padding=1)

        # 下采样路径
        self.conv1 = self._make_layer(num_feat, num_feat * 2, stride=2)      # /2
        self.conv2 = self._make_layer(num_feat * 2, num_feat * 4, stride=2)  # /4
        self.conv3 = self._make_layer(num_feat * 4, num_feat * 8, stride=2)  # /8

        # 上采样路径
        self.conv4 = self._make_layer(num_feat * 8, num_feat * 4, stride=1)
        self.conv5 = self._make_layer(num_feat * 4, num_feat * 2, stride=1)
        self.conv6 = self._make_layer(num_feat * 2, num_feat, stride=1)

        # 输出层
        self.conv7 = nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1)
        self.conv8 = nn.Conv2d(num_feat, 1, kernel_size=3, stride=1, padding=1)

    def _make_layer(self, in_channels, out_channels, stride=1):
        """创建卷积层，使用Spectral Normalization"""
        return nn.Sequential(
            nn.utils.spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
            ),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入图像，shape (B, 3, H, W)

        Returns:
            判别得分，shape (B, 1, H, W)
        """
        # 第一层
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)

        # 下采样
        x1 = self.conv1(x0)  # /2
        x2 = self.conv2(x1)  # /4
        x3 = self.conv3(x2)  # /8

        # 上采样 + 跳跃连接
        x3_up = F.interpolate(x3, scale_factor=2, mode='bilinear', align_corners=False)
        x4 = self.conv4(x3_up)
        if self.skip_connection:
            x4 = x4 + x2  # 跳跃连接

        x4_up = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=False)
        x5 = self.conv5(x4_up)
        if self.skip_connection:
            x5 = x5 + x1  # 跳跃连接

        x5_up = F.interpolate(x5, scale_factor=2, mode='bilinear', align_corners=False)
        x6 = self.conv6(x5_up)
        if self.skip_connection:
            x6 = x6 + x0  # 跳跃连接

        # 输出
        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = self.conv8(out)

        return out


# =============================================================================
# GAN Loss
# =============================================================================
class GANLoss(nn.Module):
    """
    GAN损失

    支持的类型：
    - vanilla: 原始GAN损失（使用BCEWithLogitsLoss）
    - lsgan: 最小二乘GAN损失（使用MSELoss）
    """

    def __init__(self, gan_type='vanilla', real_label_val=1.0, fake_label_val=0.0):
        """
        Args:
            gan_type: GAN类型，'vanilla' 或 'lsgan'
            real_label_val: 真实标签的值
            fake_label_val: 假标签的值
        """
        super(GANLoss, self).__init__()
        self.gan_type = gan_type
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val

        if gan_type == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == 'lsgan':
            self.loss = nn.MSELoss()
        else:
            raise NotImplementedError(f'GAN type {gan_type} is not implemented.')

    def get_target_tensor(self, input, target_is_real):
        """
        创建标签张量

        Args:
            input: 判别器的输出
            target_is_real: True表示真实样本，False表示假样本

        Returns:
            标签张量
        """
        if target_is_real:
            target_val = self.real_label_val
        else:
            target_val = self.fake_label_val

        return torch.ones_like(input) * target_val

    def forward(self, input, target_is_real):
        """
        计算GAN损失

        Args:
            input: 判别器的输出，shape (B, 1, H, W)
            target_is_real: True表示真实样本，False表示假样本

        Returns:
            GAN损失值（标量）
        """
        target_tensor = self.get_target_tensor(input, target_is_real)
        loss = self.loss(input, target_tensor)
        return loss


# =============================================================================
# LPIPS Loss（用于验证指标）
# =============================================================================
class LPIPSLoss(nn.Module):
    """
    LPIPS (Learned Perceptual Image Patch Similarity) 损失
    用于验证时的感知质量评估

    需要安装：pip install lpips
    """

    def __init__(self, net='alex'):
        """
        Args:
            net: 使用的网络，'alex' 或 'vgg'
        """
        super(LPIPSLoss, self).__init__()
        try:
            import lpips
            self.lpips = lpips.LPIPS(net=net)
            # 冻结参数
            for param in self.lpips.parameters():
                param.requires_grad = False
        except ImportError:
            raise ImportError('Please install lpips: pip install lpips')

    def forward(self, x, gt):
        """
        计算LPIPS距离

        Args:
            x: 生成图像，范围 [0, 1], shape (B, 3, H, W)
            gt: 真实图像，范围 [0, 1], shape (B, 3, H, W)

        Returns:
            LPIPS距离（越小越好）
        """
        # LPIPS期望输入范围为[-1, 1]
        x = x * 2.0 - 1.0
        gt = gt * 2.0 - 1.0

        return self.lpips(x, gt).mean()


# =============================================================================
# 测试代码
# =============================================================================
if __name__ == '__main__':
    print('Testing loss functions...')

    # 创建测试数据
    batch_size = 2
    img_size = 128
    fake = torch.randn(batch_size, 3, img_size, img_size)
    real = torch.randn(batch_size, 3, img_size, img_size)

    # 测试VGG Perceptual Loss
    print('\n1. Testing VGG Perceptual Loss...')
    vgg_loss = VGGPerceptualLoss()
    loss_perc = vgg_loss(fake, real)
    print(f'   Perceptual Loss: {loss_perc.item():.4f}')

    # 测试UNet Discriminator
    print('\n2. Testing UNet Discriminator...')
    discriminator = UNetDiscriminatorSN(num_in_ch=3, num_feat=64, skip_connection=True)
    pred = discriminator(fake)
    print(f'   Input shape: {fake.shape}')
    print(f'   Output shape: {pred.shape}')
    print(f'   Num params: {sum(p.numel() for p in discriminator.parameters()) / 1e6:.2f}M')

    # 测试GAN Loss
    print('\n3. Testing GAN Loss...')
    gan_loss = GANLoss(gan_type='vanilla')
    loss_real = gan_loss(pred, True)
    loss_fake = gan_loss(pred, False)
    print(f'   Real loss: {loss_real.item():.4f}')
    print(f'   Fake loss: {loss_fake.item():.4f}')

    # 测试LPIPS（如果已安装）
    print('\n4. Testing LPIPS Loss...')
    try:
        lpips_loss = LPIPSLoss(net='alex')
        # LPIPS期望输入范围[0, 1]
        fake_01 = (fake + 1) / 2
        real_01 = (real + 1) / 2
        loss_lpips = lpips_loss(fake_01, real_01)
        print(f'   LPIPS Loss: {loss_lpips.item():.4f}')
    except ImportError:
        print('   LPIPS not installed. Skip testing.')

    print('\nAll tests passed!')
