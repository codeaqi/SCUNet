# coding: utf-8
"""
SCUNet 盲图像去噪训练脚本 (Blind Real-world Denoising)
严格按照论文 Section 3.2 Data Synthesis 和 Figure 2 实现

实现内容：
1. 五种噪声：Gaussian, Poisson, Speckle, JPEG, Camera Sensor
2. Random Shuffle Strategy - 随机打乱降质顺序
3. Double Degradation Strategy - 两次降质
4. Resizing操作 - 同时应用于noisy和clean image

使用方法:
    python train_scunet_Blind_real_application.py --config config/train_scunet_Blind_real_application.yaml
"""

import os
import random
import argparse
import logging
import time
from datetime import datetime, timedelta
import io

import yaml
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2

from utils import utils_logger as logger_utils
from utils import utils_image as util
from models.network_scunet import SCUNet


# =============================================================================
# 噪声添加函数 - 按照论文Section 3.2实现
# =============================================================================

def add_gaussian_noise(img, noise_level_range=(2, 50), gray_noise_prob=0.4,
                       color_noise_prob=0.4):
    """
    添加广义高斯噪声（论文Equation 7和相关描述）

    Args:
        img: numpy array, HWC, float32, 范围[0,1]
        noise_level_range: 噪声等级范围 (sigma_min, sigma_max)
        gray_noise_prob: 灰度噪声概率（所有通道相同噪声）
        color_noise_prob: 彩色噪声概率（独立通道噪声）

    Returns:
        添加噪声后的图像，范围[0,1]
    """
    noise_level = random.uniform(noise_level_range[0], noise_level_range[1]) / 255.0

    # 随机选择噪声类型：灰度、彩色、或广义高斯（带相关性）
    prob = random.random()

    if prob < gray_noise_prob:
        # 灰度噪声：所有通道添加相同的噪声
        noise = np.random.randn(*img.shape[:2]).astype(np.float32) * noise_level
        noise = np.expand_dims(noise, axis=2)
        noise = np.repeat(noise, img.shape[2], axis=2)
    elif prob < gray_noise_prob + color_noise_prob:
        # 彩色独立噪声：每个通道独立的白噪声
        noise = np.random.randn(*img.shape).astype(np.float32) * noise_level
    else:
        # 广义高斯噪声：通道间有相关性（3x3协方差矩阵）
        # 生成随机协方差矩阵
        L = np.random.randn(3, 3).astype(np.float32)
        sigma_matrix = L @ L.T  # 确保协方差矩阵是半正定的
        sigma_matrix = sigma_matrix / np.max(np.abs(sigma_matrix)) * (noise_level ** 2)

        # 生成相关噪声
        noise_3d = np.random.multivariate_normal([0, 0, 0], sigma_matrix, img.shape[:2])
        noise = noise_3d.astype(np.float32)

    noisy_img = img + noise
    return np.clip(noisy_img, 0.0, 1.0)


def add_poisson_noise(img, scale_range=(2, 4)):
    """
    添加泊松噪声（论文Equation 7）

    Args:
        img: numpy array, HWC, float32, 范围[0,1]
        scale_range: 缩放因子alpha的范围

    Returns:
        添加泊松噪声后的图像
    """
    # 选择随机缩放因子
    alpha = random.uniform(scale_range[0], scale_range[1])
    scale = 10 ** alpha

    # 是否使用灰度泊松噪声
    if random.random() < 0.4:
        # 灰度泊松噪声
        img_gray = np.mean(img, axis=2, keepdims=True)
        noise = np.random.poisson(img_gray * scale) / scale - img_gray
        noise = np.repeat(noise, img.shape[2], axis=2)
        noisy_img = img + noise
    else:
        # 彩色泊松噪声
        noisy_img = np.random.poisson(img * scale).astype(np.float32) / scale

    return np.clip(noisy_img, 0.0, 1.0)


def add_speckle_noise(img, noise_level_range=(2, 50), gray_noise_prob=0.4):
    """
    添加散斑噪声（乘性噪声）

    Args:
        img: numpy array, HWC, float32, 范围[0,1]
        noise_level_range: 噪声等级范围
        gray_noise_prob: 灰度噪声概率

    Returns:
        添加散斑噪声后的图像
    """
    noise_level = random.uniform(noise_level_range[0], noise_level_range[1]) / 255.0

    if random.random() < gray_noise_prob:
        # 灰度散斑噪声
        noise = np.random.randn(*img.shape[:2]).astype(np.float32) * noise_level
        noise = np.expand_dims(noise, axis=2)
        noise = np.repeat(noise, img.shape[2], axis=2)
    else:
        # 彩色散斑噪声
        noise = np.random.randn(*img.shape).astype(np.float32) * noise_level

    noisy_img = img * (1 + noise)
    return np.clip(noisy_img, 0.0, 1.0)


def add_jpeg_compression(img, quality_range=(20, 95)):
    """
    添加JPEG压缩噪声

    Args:
        img: numpy array, HWC, float32, 范围[0,1], RGB
        quality_range: JPEG质量因子范围

    Returns:
        JPEG压缩后的图像
    """
    quality = random.randint(quality_range[0], quality_range[1])

    # 转换为uint8
    img_uint8 = (img * 255).astype(np.uint8)

    # 转换为PIL Image
    img_pil = Image.fromarray(img_uint8)

    # JPEG压缩
    buffer = io.BytesIO()
    img_pil.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    img_jpeg = Image.open(buffer)

    # 转换回numpy float32
    img_compressed = np.array(img_jpeg).astype(np.float32) / 255.0

    return img_compressed


def add_camera_sensor_noise(img, isp_params=None):
    """
    添加处理后的相机传感器噪声（论文Section 3.2 Processed camera sensor noise）

    完整实现流程（按照论文和Brooks et al.[4]）：
    1. Reverse ISP: RGB -> Bayer RAW (linear space)
       - Inverse gamma correction
       - RGB -> Bayer mosaic pattern (RGGB)
    2. 添加read noise和shot noise（Brooks et al.[4]的模型）
    3. Forward ISP: Bayer RAW -> RGB
       - Demosaicing（使用utils/ISP的demosaic_gradient）
       - White balance（使用utils/ISP的white_balance_1）
       - Tone mapping
       - Gamma correction

    注意：论文提到对clean image也要应用相同的reverse-forward tone mapping以避免color shift
          因此ISP参数（tone curve、gamma、white balance gains）需要在noisy和clean之间共享

    Args:
        img: numpy array, HWC, float32, 范围[0,1], RGB格式
        isp_params: dict或None，如果为None则生成新的ISP参数，如果提供则使用该参数
                   包含：'tone_curve_type', 'tone_gamma', 'wb_gains' (3元素数组: [R, G, B])

    Returns:
        tuple: (noisy_img, isp_params)
               - noisy_img: 添加相机噪声后的图像, HWC, float32, 范围[0,1], RGB格式
               - isp_params: 使用的ISP参数字典（供clean image使用）
                 - 'tone_curve_type': str, 'linear'/'gamma'/'log'/'sigmoid'
                 - 'tone_gamma': float, gamma值（即使不是gamma类型也会生成）
                 - 'wb_gains': ndarray, shape (3,), [R_gain, G_gain, B_gain]
    """
    # 导入ISP工具（动态导入，避免循环依赖）
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), 'utils', 'ISP'))
    from postprocess import demosaic_gradient, white_balance_1

    # =========================================================================
    # Step 1: Reverse ISP - RGB -> Linear RAW space
    # =========================================================================

    # 1.1 反向Gamma校正：sRGB -> Linear RGB
    gamma = 2.2
    img_linear = np.power(np.clip(img, 0, 1), gamma)

    # 1.2 模拟Bayer mosaic pattern（RGGB）
    # 真实相机传感器是Bayer pattern，每个像素只捕获一个颜色通道
    # 这里我们模拟这个过程：
    # - 偶行偶列：R通道
    # - 偶行奇列：G通道
    # - 奇行偶列：G通道
    # - 奇行奇列：B通道
    H, W, C = img_linear.shape
    bayer_raw = np.zeros((H, W), dtype=np.float32)

    # 转换为BGR格式（与utils/ISP工具兼容）
    img_linear_bgr = img_linear[..., ::-1].copy()

    # 填充Bayer pattern (RGGB格式)
    # 注意：img_linear_bgr是BGR格式，所以B在通道0，G在通道1，R在通道2
    bayer_raw[0::2, 0::2] = img_linear_bgr[0::2, 0::2, 2]  # R (偶行偶列)
    bayer_raw[0::2, 1::2] = img_linear_bgr[0::2, 1::2, 1]  # G (偶行奇列)
    bayer_raw[1::2, 0::2] = img_linear_bgr[1::2, 0::2, 1]  # G (奇行偶列)
    bayer_raw[1::2, 1::2] = img_linear_bgr[1::2, 1::2, 0]  # B (奇行奇列)

    # 1.3 模拟随机的相机增益（ISO）和曝光
    # Brooks et al.[4]中的模型：噪声强度与ISO和曝光相关
    iso_values = [100, 200, 400, 800, 1600, 3200]
    iso = random.choice(iso_values)

    # 根据ISO设置噪声参数（参考Brooks et al.[4]的Table 1）
    # Read noise variance: σ_r^2 = a * ISO + b
    # Shot noise variance: σ_s^2 = c * y (信号依赖)

    # 参数范围参考Brooks et al.[4]的统计结果
    read_noise_a = random.uniform(1e-8, 1e-6)
    read_noise_b = random.uniform(1e-7, 1e-5)
    shot_noise_scale = random.uniform(1e-4, 1e-2)

    # =========================================================================
    # Step 2: 在Bayer RAW space添加噪声
    # =========================================================================

    # 2.1 Read Noise（信号无关，高斯分布）
    read_variance = read_noise_a * iso + read_noise_b
    read_noise = np.random.randn(H, W).astype(np.float32) * np.sqrt(read_variance)

    # 2.2 Shot Noise（信号依赖，泊松分布近似为高斯）
    # 对于高信号，泊松分布可以用高斯近似：N(λ, λ)
    # 其中λ是信号强度
    shot_variance = bayer_raw * shot_noise_scale
    shot_noise = np.random.randn(H, W).astype(np.float32) * np.sqrt(shot_variance + 1e-10)

    # 2.3 合并噪声
    noisy_bayer = bayer_raw + read_noise + shot_noise
    noisy_bayer = np.clip(noisy_bayer, 0.0, 1.0)

    # =========================================================================
    # Step 3: Forward ISP - Bayer RAW -> RGB
    # =========================================================================

    # 3.1 Demosaicing（使用utils/ISP的Laroche-Prescott边缘感知算法）
    # demosaic_gradient的输出格式是RGB
    noisy_rgb = demosaic_gradient(noisy_bayer, pattern='rggb', clip=(0., 1.))

    # 3.2 生成或使用ISP参数（确保noisy和clean使用相同参数）
    if isp_params is None:
        # 第一次调用，生成新的ISP参数
        isp_params = {}
        isp_params['tone_curve_type'] = random.choice(['linear', 'gamma', 'log', 'sigmoid'])
        isp_params['tone_gamma'] = random.uniform(1.8, 2.4)  # 即使不是gamma类型也生成，保持一致性

        # 关键：手动生成白平衡增益，确保noisy和clean使用相同的增益
        # 模拟不同光照条件（例如：日光、白炽灯、荧光灯等）
        isp_params['wb_gains'] = np.array([
            random.uniform(0.8, 1.2),   # R gain
            random.uniform(0.95, 1.05),  # G gain (通常接近1)
            random.uniform(0.8, 1.2)     # B gain
        ], dtype=np.float32)
    # 如果isp_params不为None，则使用提供的参数

    # 3.3 White Balance - 使用共享的增益（而非自动计算）
    # 关键改动：不再使用white_balance_1（会自动计算增益），而是手动应用增益
    wb_gains = isp_params['wb_gains']
    r, g, b = cv2.split(noisy_rgb)
    r = r * wb_gains[0]
    g = g * wb_gains[1]
    b = b * wb_gains[2]
    noisy_wb = cv2.merge([r, g, b])
    noisy_wb = np.clip(noisy_wb, 0.0, 1.0)

    # 3.4 Color Space Conversion（简化：直接使用RGB）
    # 真实实现：Camera RGB -> XYZ (D50) -> linear RGB
    # 这里跳过，因为demosaic_gradient已经输出标准RGB

    # 3.5 Tone Mapping
    # 论文提到从Grossberg & Nayar[14]选择最佳fitted tone curves
    tone_curve_type = isp_params['tone_curve_type']
    tone_gamma = isp_params['tone_gamma']

    if tone_curve_type == 'linear':
        noisy_tone = noisy_wb
    elif tone_curve_type == 'gamma':
        # Gamma tone mapping
        noisy_tone = np.power(noisy_wb, 1.0 / tone_gamma)
    elif tone_curve_type == 'log':
        # Log tone mapping
        noisy_tone = np.log1p(noisy_wb * 10) / np.log1p(10)
    else:  # sigmoid
        # Sigmoid tone mapping
        noisy_tone = 1 / (1 + np.exp(-10 * (noisy_wb - 0.5)))

    # 3.6 Gamma Correction（最后一步）
    noisy_gamma = np.power(np.clip(noisy_tone, 0, 1), 1.0 / gamma)

    # 3.7 转换回RGB格式（从BGR）
    # demosaic_gradient输出的是RGB格式，不需要转换
    noisy_output = noisy_gamma[..., ::-1]  # RGB格式输出

    # =========================================================================
    # 重要：返回ISP参数，供clean image使用相同的参数
    # 论文要求noisy和clean必须使用相同的tone mapping参数以避免color shift
    # =========================================================================

    return np.clip(noisy_output, 0.0, 1.0), isp_params


def apply_tone_mapping_to_clean(img, isp_params):
    """
    对clean image应用完整的reverse-forward ISP流程（不添加噪声）

    论文Section 3.2明确提到：forward-reverse tone mapping可能导致color shift，
    所以需要对clean image也应用reverse-forward tone mapping。

    关键：必须使用与noisy image相同的ISP参数（tone curve类型、gamma等），
    否则会造成color shift和misalignment，违反论文要求。

    为了与add_camera_sensor_noise保持一致，这里也应用完整的Bayer+ISP流程（但不添加噪声）。
    这样可以确保noisy和clean image经过相同的demosaic插值和ISP处理，避免任何color shift。

    Args:
        img: numpy array, HWC, float32, 范围[0,1], RGB格式
        isp_params: dict，必须提供！包含与noisy image相同的ISP参数
                   包含：
                   - 'tone_curve_type': str, tone curve类型
                   - 'tone_gamma': float, gamma值
                   - 'wb_gains': ndarray, shape (3,), 白平衡增益 [R, G, B]

    Returns:
        应用ISP处理后的图像, HWC, float32, 范围[0,1], RGB格式
    """
    # 导入ISP工具
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), 'utils', 'ISP'))
    from postprocess import demosaic_gradient, white_balance_1

    # =========================================================================
    # Step 1: Reverse ISP - RGB -> Bayer RAW
    # =========================================================================

    # 1.1 反向Gamma校正
    gamma = 2.2
    img_linear = np.power(np.clip(img, 0, 1), gamma)

    # 1.2 模拟Bayer mosaic pattern（RGGB）
    H, W, C = img_linear.shape
    bayer_raw = np.zeros((H, W), dtype=np.float32)

    # 转换为BGR格式
    img_linear_bgr = img_linear[..., ::-1].copy()

    # 填充Bayer pattern (RGGB格式)
    bayer_raw[0::2, 0::2] = img_linear_bgr[0::2, 0::2, 2]  # R
    bayer_raw[0::2, 1::2] = img_linear_bgr[0::2, 1::2, 1]  # G
    bayer_raw[1::2, 0::2] = img_linear_bgr[1::2, 0::2, 1]  # G
    bayer_raw[1::2, 1::2] = img_linear_bgr[1::2, 1::2, 0]  # B

    # 注意：这里不添加噪声

    # =========================================================================
    # Step 2: Forward ISP - Bayer RAW -> RGB
    # =========================================================================

    # 2.1 Demosaicing
    clean_rgb = demosaic_gradient(bayer_raw, pattern='rggb', clip=(0., 1.))

    # 2.2 White Balance - 使用与noisy image相同的增益
    # 关键：必须使用相同的wb_gains，否则会导致color shift
    wb_gains = isp_params['wb_gains']
    r, g, b = cv2.split(clean_rgb)
    r = r * wb_gains[0]
    g = g * wb_gains[1]
    b = b * wb_gains[2]
    clean_wb = cv2.merge([r, g, b])
    clean_wb = np.clip(clean_wb, 0.0, 1.0)

    # 2.3 Tone Mapping - 使用与noisy image相同的参数
    tone_curve_type = isp_params['tone_curve_type']
    tone_gamma = isp_params['tone_gamma']

    if tone_curve_type == 'linear':
        clean_tone = clean_wb
    elif tone_curve_type == 'gamma':
        clean_tone = np.power(clean_wb, 1.0 / tone_gamma)
    elif tone_curve_type == 'log':
        clean_tone = np.log1p(clean_wb * 10) / np.log1p(10)
    else:  # sigmoid
        clean_tone = 1 / (1 + np.exp(-10 * (clean_wb - 0.5)))

    # 2.4 Gamma Correction
    clean_gamma = np.power(np.clip(clean_tone, 0, 1), 1.0 / gamma)

    # 2.5 转换回RGB格式
    clean_output = clean_gamma[..., ::-1]  # RGB格式输出

    return np.clip(clean_output, 0.0, 1.0)


def apply_resizing(img, scale_range=(0.5, 2.0)):
    """
    应用随机缩放（论文Section 3.2 Resizing）

    Args:
        img: numpy array, HWC, float32, 范围[0,1]
        scale_range: 缩放因子范围

    Returns:
        缩放后的图像（保持原始尺寸）
    """
    h, w = img.shape[:2]
    scale = random.uniform(scale_range[0], scale_range[1])

    # 随机选择插值方法
    interp_methods = [cv2.INTER_LINEAR, cv2.INTER_CUBIC]
    interp = random.choice(interp_methods)

    # 缩放
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    # 恢复原始尺寸
    img_restored = cv2.resize(img_resized, (w, h), interpolation=interp)

    return np.clip(img_restored, 0.0, 1.0)


# =============================================================================
# 数据合成流水线 - 按照论文Figure 2实现
# =============================================================================

def degradation_pipeline(clean_img, config):
    """
    完整的降质流水线（论文Figure 2）

    包含：
    1. Random Shuffle Strategy
    2. Double Degradation Strategy
    3. 五种噪声类型和Resizing

    Args:
        clean_img: numpy array, HWC, float32, 范围[0,1], RGB
        config: 配置字典

    Returns:
        noisy_img: 降质后的noisy图像
        clean_img: 对应的clean图像（可能经过resizing）
    """
    # 定义降质操作列表
    degradations = []

    # Gaussian和JPEG总是添加（概率为1）
    degradations.append(('gaussian', 1.0))
    degradations.append(('jpeg', 1.0))

    # 其他降质操作概率为0.5
    degradations.append(('poisson', 0.5))
    degradations.append(('speckle', 0.5))
    degradations.append(('camera', 0.5))
    degradations.append(('resize', 0.5))

    # Random Shuffle - 随机打乱降质顺序
    random.shuffle(degradations)

    # 应用第一次降质序列
    current_img = clean_img.copy()
    applied_resize_to_clean = False

    for deg_type, prob in degradations:
        if random.random() < prob:
            if deg_type == 'gaussian':
                current_img = add_gaussian_noise(
                    current_img,
                    noise_level_range=tuple(config['gaussian_noise_range']),
                    gray_noise_prob=config.get('gray_noise_prob', 0.4),
                    color_noise_prob=config.get('color_noise_prob', 0.4)
                )
            elif deg_type == 'poisson':
                current_img = add_poisson_noise(
                    current_img,
                    scale_range=tuple(config['poisson_scale_range'])
                )
            elif deg_type == 'speckle':
                current_img = add_speckle_noise(
                    current_img,
                    noise_level_range=tuple(config['speckle_noise_range']),
                    gray_noise_prob=config.get('gray_noise_prob', 0.4)
                )
            elif deg_type == 'jpeg':
                current_img = add_jpeg_compression(
                    current_img,
                    quality_range=tuple(config['jpeg_quality_range'])
                )
            elif deg_type == 'camera':
                # Camera noise需要特殊处理：对clean image也应用reverse-forward tone mapping
                # 论文明确提到这是为了避免color shift
                # 关键：noisy和clean必须使用相同的ISP参数（tone curve、gamma等）
                current_img, isp_params = add_camera_sensor_noise(current_img)
                # 对clean image应用相同的tone mapping（不加噪声）
                clean_img = apply_tone_mapping_to_clean(clean_img, isp_params)
            elif deg_type == 'resize':
                # Resizing需要同时应用到noisy和clean
                scale = random.uniform(config['resize_scale_range'][0],
                                     config['resize_scale_range'][1])
                h, w = current_img.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])

                # 对noisy image进行resize
                current_img = cv2.resize(current_img, (new_w, new_h), interpolation=interp)
                current_img = cv2.resize(current_img, (w, h), interpolation=interp)

                # 对clean image也进行相同的resize
                clean_img = cv2.resize(clean_img, (new_w, new_h), interpolation=interp)
                clean_img = cv2.resize(clean_img, (w, h), interpolation=interp)
                applied_resize_to_clean = True

    # Double Degradation Strategy - 应用第二次降质
    if config.get('double_degradation', True):
        # 重新shuffle
        random.shuffle(degradations)

        for deg_type, prob in degradations:
            if random.random() < prob:
                if deg_type == 'gaussian':
                    current_img = add_gaussian_noise(
                        current_img,
                        noise_level_range=tuple(config['gaussian_noise_range'])
                    )
                elif deg_type == 'poisson':
                    current_img = add_poisson_noise(
                        current_img,
                        scale_range=tuple(config['poisson_scale_range'])
                    )
                elif deg_type == 'speckle':
                    current_img = add_speckle_noise(
                        current_img,
                        noise_level_range=tuple(config['speckle_noise_range'])
                    )
                elif deg_type == 'jpeg':
                    current_img = add_jpeg_compression(
                        current_img,
                        quality_range=tuple(config['jpeg_quality_range'])
                    )
                elif deg_type == 'camera':
                    # 第二次降质中的camera noise也需要共享ISP参数
                    current_img, isp_params = add_camera_sensor_noise(current_img)
                    clean_img = apply_tone_mapping_to_clean(clean_img, isp_params)
                elif deg_type == 'resize':
                    scale = random.uniform(config['resize_scale_range'][0],
                                         config['resize_scale_range'][1])
                    h, w = current_img.shape[:2]
                    new_h, new_w = int(h * scale), int(w * scale)
                    interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])

                    current_img = cv2.resize(current_img, (new_w, new_h), interpolation=interp)
                    current_img = cv2.resize(current_img, (w, h), interpolation=interp)

                    clean_img = cv2.resize(clean_img, (new_w, new_h), interpolation=interp)
                    clean_img = cv2.resize(clean_img, (w, h), interpolation=interp)

    noisy_img = np.clip(current_img, 0.0, 1.0)
    clean_img = np.clip(clean_img, 0.0, 1.0)

    return noisy_img, clean_img


# =============================================================================
# 数据集类
# =============================================================================

class BlindDenoisingDataset(Dataset):
    """
    盲去噪训练数据集，在线合成noisy/clean图像对
    """

    def __init__(self, dataroot, patch_size, hq_size, augment=True, config=None):
        """
        Args:
            dataroot: 高质量图像路径
            patch_size: 最终训练patch大小（128x128）
            hq_size: 高质量图像裁剪大小（544x544）
            augment: 是否进行数据增广
            config: 降质配置参数
        """
        self.paths = util.get_image_paths(dataroot)
        self.patch_size = patch_size
        self.hq_size = hq_size
        self.augment = augment
        self.config = config

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # 读取高质量图像，HWC格式，uint8类型
        img = util.imread_uint(self.paths[idx], n_channels=3)
        img = util.uint2single(img)  # 转换为float32，范围0-1

        # 随机裁剪高质量patch（544x544）
        h, w = img.shape[:2]
        if h < self.hq_size or w < self.hq_size:
            # 如果图像太小，先resize
            scale = max(self.hq_size / h, self.hq_size / w) * 1.1
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)
            h, w = img.shape[:2]

        top = random.randint(0, h - self.hq_size)
        left = random.randint(0, w - self.hq_size)
        img_hq = img[top:top + self.hq_size, left:left + self.hq_size, :]

        # 应用降质流水线，生成noisy/clean pair
        noisy_img, clean_img = degradation_pipeline(img_hq, self.config)

        # 从降质后的图像中随机裁剪训练patch（128x128）
        h_deg, w_deg = noisy_img.shape[:2]
        top_patch = random.randint(0, h_deg - self.patch_size)
        left_patch = random.randint(0, w_deg - self.patch_size)

        noisy_patch = noisy_img[top_patch:top_patch + self.patch_size,
                                left_patch:left_patch + self.patch_size, :]
        clean_patch = clean_img[top_patch:top_patch + self.patch_size,
                                left_patch:left_patch + self.patch_size, :]

        # 数据增广：随机翻转和旋转
        if self.augment:
            mode = random.randint(0, 7)
            noisy_patch = util.augment_img(noisy_patch, mode=mode)
            clean_patch = util.augment_img(clean_patch, mode=mode)

        # 转换为CHW格式的tensor
        noisy_tensor = util.single2tensor3(noisy_patch)
        clean_tensor = util.single2tensor3(clean_patch)

        return noisy_tensor, clean_tensor


class ValDataset(Dataset):
    """验证数据集，使用简单的高斯噪声"""

    def __init__(self, dataroot, noise_level=25):
        self.paths = util.get_image_paths(dataroot)
        self.noise_level = noise_level

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # 读取clean图像
        clean = util.imread_uint(self.paths[idx], n_channels=3)
        clean = util.uint2single(clean)

        # 添加固定等级的高斯噪声
        noise = np.random.randn(*clean.shape).astype(np.float32) * (self.noise_level / 255.0)
        noisy = clean + noise
        noisy = np.clip(noisy, 0.0, 1.0)

        # 转换为tensor
        noisy_tensor = util.single2tensor3(noisy)
        clean_tensor = util.single2tensor3(clean)

        return noisy_tensor, clean_tensor


# =============================================================================
# 工具函数
# =============================================================================

def load_config(config_path):
    """从yaml文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def set_random_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate(model, val_loader, device, logger):
    """验证函数"""
    model.eval()
    psnr_list = []

    with torch.no_grad():
        for noisy, clean in val_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            output = model(noisy)

            # 转换为uint8计算PSNR
            out_img = util.tensor2uint(output)
            gt_img = util.tensor2uint(clean)
            psnr = util.calculate_psnr(out_img, gt_img, border=0)
            psnr_list.append(psnr)

    model.train()

    if len(psnr_list) == 0:
        return 0.0
    avg_psnr = sum(psnr_list) / len(psnr_list)
    return avg_psnr


def save_checkpoint(model, optimizer, current_iter, save_dir, filename):
    """保存checkpoint"""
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
                        default='config/train_scunet_Blind_real_application.yaml',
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
    train_dataset = BlindDenoisingDataset(
        config['train_dir'],
        config['patch_size'],
        config['hq_size'],
        augment=True,
        config=config['degradation']
    )

    val_dataset = ValDataset(
        config['val_dir'],
        noise_level=config.get('val_noise_level', 25)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config.get('pin_memory', True),
        prefetch_factor=config.get('prefetch_factor', 2),
        persistent_workers=config.get('persistent_workers', False),
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config.get('pin_memory', True)
    )

    # =========================================================================
    # 创建模型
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
    logger.info('=' * 80)
    logger.info('SCUNet 盲图像去噪训练 (Blind Real-world Denoising)')
    logger.info('=' * 80)
    logger.info('设备: {}'.format(device))
    logger.info('训练样本数: {}'.format(len(train_dataset)))
    logger.info('验证样本数: {}'.format(len(val_dataset)))
    logger.info('模型配置: in_nc={}, config={}, dim={}'.format(
        model_config['in_nc'], model_config['config'], model_config['dim']))
    logger.info('Batch size: {}'.format(config['batch_size']))
    logger.info('Patch size: {}'.format(config['patch_size']))
    logger.info('HQ size: {}'.format(config['hq_size']))
    logger.info('初始学习率: {}'.format(config['lr']))
    logger.info('总迭代次数: {}'.format(config['total_iters']))
    logger.info('=' * 80)
    logger.info('降质策略配置:')
    logger.info('  Gaussian噪声范围: {}'.format(config['degradation']['gaussian_noise_range']))
    logger.info('  Poisson缩放范围: {}'.format(config['degradation']['poisson_scale_range']))
    logger.info('  JPEG质量范围: {}'.format(config['degradation']['jpeg_quality_range']))
    logger.info('  Resize缩放范围: {}'.format(config['degradation']['resize_scale_range']))
    logger.info('  Double Degradation: {}'.format(config['degradation'].get('double_degradation', True)))
    logger.info('=' * 80)

    # 计算模型参数量
    num_params = sum(p.numel() for p in model.parameters())
    logger.info('模型参数量: {:.2f}M'.format(num_params / 1e6))

    # =========================================================================
    # 加载预训练模型
    # =========================================================================
    if config.get('pretrained') is not None:
        pretrained_path = config['pretrained']
        if os.path.exists(pretrained_path):
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            if 'model' in pretrained_dict:
                model.load_state_dict(pretrained_dict['model'])
            else:
                model.load_state_dict(pretrained_dict)
            logger.info('加载预训练模型: {}'.format(pretrained_path))

    # =========================================================================
    # 恢复训练
    # =========================================================================
    start_iter = 0
    if config.get('resume') is not None:
        resume_path = config['resume']
        if os.path.exists(resume_path):
            checkpoint = torch.load(resume_path, map_location=device)
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_iter = checkpoint['iter']
            logger.info('从迭代 {} 恢复训练'.format(start_iter))

    # =========================================================================
    # 训练循环
    # =========================================================================
    total_iters = config['total_iters']
    save_every = config['save_every']
    val_every = config['val_every']
    log_every = config['log_every']

    best_psnr = 0.0
    current_iter = start_iter
    train_start_time = time.time()

    model.train()

    logger.info('开始训练...')
    logger.info('=' * 80)

    while current_iter < total_iters:
        for noisy, clean in train_loader:
            iter_start_time = time.time()
            current_iter += 1

            if current_iter > total_iters:
                break

            # 将数据移到GPU
            noisy = noisy.to(device)
            clean = clean.to(device)

            # 前向传播
            optimizer.zero_grad()
            output = model(noisy)
            loss = criterion(output, clean)

            # 反向传播
            loss.backward()
            optimizer.step()

            # 打印日志
            if current_iter % log_every == 0:
                current_lr = optimizer.param_groups[0]['lr']
                iter_time = time.time() - iter_start_time

                # 计算ETA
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

                logger.info('Iter [{}/{}] Loss: {:.6f} LR: {:.6e} Time: {:.3f}s ETA: {}'.format(
                    current_iter, total_iters, loss.item(), current_lr, iter_time, eta_str))

            # 验证
            if current_iter % val_every == 0:
                val_psnr = validate(model, val_loader, device, logger)
                logger.info('验证 Iter {}: PSNR = {:.4f} dB'.format(current_iter, val_psnr))

                # 保存最佳模型
                if val_psnr > best_psnr:
                    best_psnr = val_psnr
                    save_checkpoint(model, optimizer, current_iter, save_dir, 'best')
                    logger.info('保存最佳模型，PSNR = {:.4f} dB'.format(best_psnr))

            # 定期保存checkpoint
            if current_iter % save_every == 0:
                save_checkpoint(model, optimizer, current_iter, save_dir,
                              'iter_{}'.format(current_iter))
                logger.info('保存checkpoint: iter_{}.pth'.format(current_iter))

    # 保存最终模型
    save_checkpoint(model, optimizer, current_iter, save_dir, 'latest')
    logger.info('=' * 80)
    logger.info('训练完成！')
    logger.info('最佳PSNR: {:.4f} dB'.format(best_psnr))
    logger.info('=' * 80)


if __name__ == '__main__':
    main()
