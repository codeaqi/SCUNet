from typing import Any, Dict, Sequence, Tuple, Union, cast
import argparse
import torch
import time
import datetime
import traceback
# from avgrage_meter import AvgrageMeter
import logging
import numpy as np
from scipy.ndimage.filters import convolve
import cv2
import os

def bgr_to_hsv_float64(bgr_img):
    """
    将 BGR 图像从 float64 格式转换为 HSV
    :param bgr_img: 输入的 BGR 图像，值范围为 [0, 1]
    :return: HSV 图像，H 通道范围 [0, 1]，S 和 V 通道范围 [0, 1]
    """
    b, g, r = bgr_img[..., 0], bgr_img[..., 1], bgr_img[..., 2]
    max_val = np.max(bgr_img, axis=-1)
    min_val = np.min(bgr_img, axis=-1)
    delta = max_val - min_val

    # Hue calculation
    h = np.zeros_like(max_val)
    mask = delta > 0  # 仅对非灰色像素计算色调
    r_eq_max = (r == max_val) & mask
    g_eq_max = (g == max_val) & mask
    b_eq_max = (b == max_val) & mask

    h[r_eq_max] = (g[r_eq_max] - b[r_eq_max]) / delta[r_eq_max] % 6
    h[g_eq_max] = (b[g_eq_max] - r[g_eq_max]) / delta[g_eq_max] + 2
    h[b_eq_max] = (r[b_eq_max] - g[b_eq_max]) / delta[b_eq_max] + 4
    h /= 6  # 将色调归一化到 [0, 1]

    # Saturation calculation
    s = np.zeros_like(max_val)
    s[mask] = delta[mask] / max_val[mask]

    # Value calculation
    v = max_val

    return np.stack([h, s, v], axis=-1)


def hsv_to_bgr_float64(hsv_img):
    """
    将 HSV 图像从 float64 格式转换回 BGR
    :param hsv_img: 输入的 HSV 图像，H 通道范围 [0, 1]，S 和 V 通道范围 [0, 1]
    :return: BGR 图像，值范围为 [0, 1]
    """
    h, s, v = hsv_img[..., 0], hsv_img[..., 1], hsv_img[..., 2]
    h = h * 6  # 转换回 [0, 6] 区间

    c = v * s
    x = c * (1 - np.abs(h % 2 - 1))
    m = v - c

    z = np.zeros_like(h)
    bgr = np.zeros_like(hsv_img)

    # 区间判断并计算 RGB
    cond = [(h < 1), (h < 2), (h < 3), (h < 4), (h < 5), (h <= 6)]
    values = [
        (z, x, c),
        (z, c, x),
        (x, c, z),
        (c, x, z),
        (c, z, x),
        (x, z, c),
    ]
    for i, (b, g, r) in enumerate(values):
        mask = cond[i]
        bgr[..., 0][mask] = b[mask]
        bgr[..., 1][mask] = g[mask]
        bgr[..., 2][mask] = r[mask]

    return bgr + m[..., None]  # 加回基值

def rggb_to_bgr(img):
    if img.shape[2] == 4:
        img_out = np.zeros([img.shape[0], img.shape[1], 3])
        img_out[:, :, 0] = img[..., 3]
        img_out[:, :, 1] = (img[..., 1] + img[..., 2]) / 2
        img_out[:, :, 2] = img[..., 0]
    else:
        img_out = np.zeros([img.shape[1], img.shape[2], 3])
        img_out[:, :, 0] = img[3]
        img_out[:, :, 1] = (img[1] + img[2]) / 2
        img_out[:, :, 2] = img[0]
    return img_out

def bgr_to_yuv(img):
    """
    手动将 BGR 图像转换为 YUV 色彩空间
    假设输入 img 的值范围在 [0, 1]
    """
    # 定义转换矩阵
    transform_matrix = np.array([[0.114, 0.587, 0.299],
                                 [0.436, -0.28886, -0.14713],
                                 [-0.10001, -0.51499, 0.615]], dtype=np.float64)
    
    # 执行矩阵运算
    yuv_img = img @ transform_matrix.T
    yuv_img[..., 1:] += 0.5  # 将 U 和 V 的范围从 [-0.5, 0.5] 调整为 [0, 1]
    return yuv_img

def yuv_to_bgr(img):
    """
    手动将 YUV 图像转换回 BGR 色彩空间
    假设输入 img 的值范围为 Y [0, 1]，U 和 V [0, 1]
    """
    # 定义逆转换矩阵
    inverse_matrix = np.array([[1.000, 2.03211, 0.000],
                               [1.000, -0.39465, -0.58060],
                               [1.000, 0.000, 1.13983]], dtype=np.float64)
    
    # 调整 U 和 V 的范围回到 [-0.5, 0.5]
    img = img.copy()
    img[..., 1:] -= 0.5

    # 执行矩阵运算
    bgr_img = img @ inverse_matrix.T
    return np.clip(bgr_img, 0, 1)  # 确保值在 [0, 1] 范围内

def do_wb(img):
    means = img.mean(axis=(0, 1))
    img_out = img * means.max() / means.clip(1e-6)
    return img_out

def do_gamma(img, gamma=2.2):
    img_l = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]

    img_out = img * np.expand_dims((img_l ** (1 / gamma)) / img_l.clip(1e-6), 2)
    return img_out   

""" 把 4 通道重新铺成原始的 Bayer 网格，后续 demosaic、白平衡等步骤在 RAW 帧空间域继续处理。 """
def unpack(data): # 拆分C通道顺序 RGGB  (H/2,W/2,C)
    result = np.zeros([data.shape[0] * 2, data.shape[1] * 2]) # 全0数组 (H/2 *2,w/2 *2)
    result[::2, ::2] = data[..., 0] #提取第0个通道，回填到R，
    result[::2, 1::2] = data[..., 1] #提取第1个通道，回填到G，偶行奇列
    result[1::2, ::2] = data[..., 2]
    result[1::2, 1::2] = data[..., 3]
    return result #(1080, 1920)

"""在偏黄的光下，R通道会被削弱、B通道会增强，让本来应该是白的物体重新呈现白色"""
def white_balance_1(img):
    """白平衡就是“告诉相机，这种光线下本来该是白的东西是什么颜色”，并据此修正三个通道的比例，让色调恢复自然。"""
    '''
    第一种简单的求均值白平衡法
    :param img: cv2.imread读取的图片数据
    :return: 返回的白平衡结果图片数据
    '''
    # 读取图像
    r, g, b = cv2.split(img)
    r_avg = cv2.mean(r)[0]
    g_avg = cv2.mean(g)[0]
    b_avg = cv2.mean(b)[0]
    # 求各个通道所占增益
    k = (r_avg + g_avg + b_avg) / 3
    kr = k / (r_avg+1e-6)
    kg = k / (g_avg+1e-6)
    kb = k / (b_avg+1e-6)
    r = r * kr
    g = g * kg
    b = b * kb

    balance_img = cv2.merge([r, g, b])
    return balance_img

def usmSharpen(src, m=5, sigma=105, amount=0.6):
    blur_img = cv2.GaussianBlur(src, (m, m), sigma)
    dst = src * (1+0.6) + (-0.6) * blur_img

    return dst

def hdrSharpen(src, alpha=1.5, beta=0.1):
    """
    基于对比度提升的 HDR 锐化，支持 float64 数据类型
    :param src: 输入图像，范围 [0, 1] 或 [0, 255]，类型 float64
    :param alpha: 边缘增强强度
    :param beta: 对比度调整强度
    :return: 锐化后的图像
    """
    # 确保输入为 float64
    src = src.astype(np.float64)
    
    # 高斯模糊
    blur = cv2.GaussianBlur(src, (5, 5), 2)
    
    # 边缘增强
    edge = src - blur
    
    # 提高对比度
    sharpened = src + alpha * edge + beta * (edge * edge)
    
    # 防止值溢出
    sharpened = np.clip(sharpened, 0, 1 if src.max() <= 1 else 255)
    
    return sharpened

def multiScaleSharpen(src, levels=3, alpha=1.0):
    """
    多尺度金字塔锐化，支持 float64 数据类型
    :param src: 输入图像，范围 [0, 1] 或 [0, 255]，类型 float64
    :param levels: 金字塔层数
    :param alpha: 锐化强度
    :return: 锐化后的图像
    """
    # 确保输入为 float64
    src = src.astype(np.float64)
    
    # 构建高斯金字塔
    gaussian_pyramid = [src]
    for _ in range(levels):
        src = cv2.pyrDown(src)
        gaussian_pyramid.append(src)

    # 重建图像并增强细节
    for i in range(levels, 0, -1):
        upsampled = cv2.pyrUp(gaussian_pyramid[i])
        if upsampled.shape[:2] != gaussian_pyramid[i - 1].shape[:2]:
            upsampled = cv2.resize(upsampled, (gaussian_pyramid[i - 1].shape[1], gaussian_pyramid[i - 1].shape[0]))
        gaussian_pyramid[i - 1] += alpha * (gaussian_pyramid[i - 1] - upsampled)
    
    # 返回多尺度锐化结果
    result = gaussian_pyramid[0]
    result = np.clip(result, 0, 1 if result.max() <= 1 else 255)
    
    return result

def gamma_h(img):
    def log_avg(i):
        import math
        return math.exp(np.log(i.clip(1e-12)).mean())

    img_avg = log_avg(img)
    # img = np.log(img / img_avg + 1) / np.log(1 / img_avg + 1)

    # target = 0.4  # (img.mean() + 0.4) / 2
    target = (img.mean() + 0.4) / 2
    gamma = np.log(target) / np.log(img_avg)
    print(gamma)
    return img ** gamma


def improveUSM3(src, m=0, sigma=55, threshold=0.001, amount=0.6):
    blur = cv2.GaussianBlur(src, (m, m), sigma)
    diff = src - blur
    mask = abs(diff) < threshold
    # mask = diff < diff.mean()
    dst = cv2.addWeighted(src, 1+amount, blur, -1*amount, 0)

    mask = mask.astype(src.dtype)
    mask2 = cv2.GaussianBlur(mask, (m, m), sigma)
    res = src*mask2+dst*(1-mask2)

    return res


def CONV(i,w):
    return convolve(i, weights=w, mode='reflect')

""" RAW只包含单通道的Bayer像素，先用插值算法为每个像素补齐缺失的R/G/B,从而得到完整RGB图。"""
def demosaic_gradient(cfa, pattern='rggb', clip=(0., 1.)):
    """Based on Laroche-Prescott,边缘感知的颜色插值算法，用于从 Bayer 模式的原始图像数据重建全彩色图像"""

    # pull G channel 先按 Bayer 位置提取已有的绿色像素
    offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
    g = np.zeros_like(cfa)
    for c, (m, n) in zip(pattern, offsets):
        if c == 'g':
            g[m::2, n::2] = cfa[m::2, n::2]
    # compute offets of R and B channels
    rb_offsets = [(rb, (m, n)) for rb, (m, n) in zip(pattern, offsets) if rb in 'rb']

    # edge-sensitive estimation of missing G channel 对 R/B 位置的像素：通过水平/垂直方向的卷积核比较梯度大小确定边缘方向，再在对应方向用加权平均估计缺失的 G 值。
    for _, (m, n) in rb_offsets:  # for R and B channels
        c = cfa[m::2, n::2]  # pull color channel
        # detect edge orientation
        kernel = [[0.5, -1, 0.5]]
        a = np.abs(CONV(c, kernel))
        b = np.abs(CONV(c, np.rot90(kernel)))
        o = np.zeros_like(cfa)
        o[m::2, n::2] = (a < b)
        # produce two luminance estimates, one for each axis
        kernel = [[0.5, 0, 0.5]]
        h = CONV(cfa, kernel)
        v = CONV(cfa, np.rot90(kernel))
        # weight luminance estimates according to edge orientation
        e = (o * h) + ((1 - o) * v)
        g[m::2, n::2] = e[m::2, n::2]

    # interpolation kernel w for difference channel 构造加权卷积核 w，
    (a, A) = (0.25, 0.5)
    w = [[a, A, a],
         [A, 1, A],
         [a, A, a]]

    rb = {}
    # estimate R and B channel C by as g + (C - g) * w  分别对 R、B 通道计算 (C - G) 的差值项，用卷积插值方式重建完整 R/B 通道，最后把原本采集的位置值写回，保证采样点不被改动。
    for ch, (m, n) in rb_offsets:  # over R and B
        # pull color channel C
        c = np.zeros_like(cfa)
        c[m::2, n::2] = cfa[m::2, n::2]
        # generate difference channel C - geod_3d_g41_cat_avg_de
        d = np.zeros_like(cfa)
        d[m::2, n::2] = (c - g)[m::2, n::2]
        # estimate C as g + (C - g) * w
        e = g + CONV(d, w)
        # add back in originally sampled data
        e[m::2, n::2] = cfa[m::2, n::2]
        rb[ch] = e

    return np.dstack((rb['r'], g, rb['b'])).clip(clip[0], clip[1])     # 使用 np.dstack 把重建好的 R、G、B 通道合并成 3 通道彩色图像，并通过 clip 保持在 [0,1]。

def adjust_saturation_yuv(img, factor=1.2):
    # Step 1: Convert image from BGR to YUV
    yuv_img = bgr_to_yuv(img)

    # Step 2: Adjust U and V channels for saturation
    yuv_img[..., 1] = np.clip((yuv_img[..., 1] - 0.5) * factor + 0.5, 0, 1)  # U channel (Cb)
    yuv_img[..., 2] = np.clip((yuv_img[..., 2] - 0.5) * factor + 0.5, 0, 1)  # V channel (Cr)

    # Step 3: Convert back to BGR
    return yuv_to_bgr(yuv_img)

def adjust_brightness_yuv(img, brightness=0):
    """
    Adjust the brightness of the image in YUV color space.
    :param img: Input image in BGR format.
    :param brightness: Brightness offset. Positive values brighten the image, negative values darken it.
    :return: Image with adjusted brightness.
    """
    # Convert image from BGR to YUV
    yuv_img = bgr_to_yuv(img)
    
    # Adjust brightness (modify Y channel)
    yuv_img[..., 0] = np.clip(yuv_img[..., 0] + brightness, 0, 1)  # Y channel (brightness)
    
    # Convert back to BGR
    return yuv_to_bgr(yuv_img)

def adjust_contrast_yuv(img, contrast=1.0):
    """
    Adjust the contrast of the image in YUV color space.
    :param img: Input image in BGR format.
    :param contrast: Contrast factor. Values > 1 increase contrast, values < 1 decrease contrast.
    :return: Image with adjusted contrast.
    """
    # Convert image from BGR to YUV
    yuv_img = bgr_to_yuv(img)
    
    # Adjust contrast (modify Y channel)
    y_mean = np.mean(yuv_img[..., 0])  # 计算 Y 通道的均值
    yuv_img[..., 0] = np.clip(contrast * (yuv_img[..., 0] - y_mean) + y_mean, 0, 1)  # Y channel (contrast)
    
    # Convert back to BGR
    return yuv_to_bgr(yuv_img)

def adjust_hue_yuv(img, hue_shift):
    """
    调整色调，适用于 BGR 格式的 float64 图像
    :param img: 输入的 BGR 图像
    :param hue_shift: 色调偏移量（弧度），正值顺时针，负值逆时针
    :return: 调整色调后的 BGR 图像
    """
    # 转换为 YUV 色彩空间
    yuv_img = bgr_to_yuv(img)

    # 获取 U 和 V 通道
    u = yuv_img[..., 1] - 0.5  # 转换到 [-0.5, 0.5] 范围
    v = yuv_img[..., 2] - 0.5  # 转换到 [-0.5, 0.5] 范围

    # 计算旋转后的 U 和 V 值
    cos_hue = np.cos(hue_shift)
    sin_hue = np.sin(hue_shift)
    u_new = u * cos_hue - v * sin_hue
    v_new = u * sin_hue + v * cos_hue

    # 调整回 [0, 1] 范围
    yuv_img[..., 1] = np.clip(u_new + 0.5, 0, 1)
    yuv_img[..., 2] = np.clip(v_new + 0.5, 0, 1)

    # 转回 BGR 色彩空间
    return yuv_to_bgr(yuv_img)

def adjust_hue_hsv_float64(img, hue_shift):
    """
    调整色调，适用于 BGR 格式的 float64 图像
    :param img: 输入的 BGR 图像，值范围为 [0, 1]
    :param hue_shift: 色调偏移量（弧度），正值顺时针，负值逆时针
    :return: 调整色调后的 BGR 图像
    """
    # 转换为 HSV
    hsv_img = bgr_to_hsv_float64(img)

    # 调整 H 通道
    hsv_img[..., 0] = (hsv_img[..., 0] + hue_shift / (2 * np.pi)) % 1  # H 通道范围为 [0, 1]

    # 转回 BGR
    adjusted_bgr_img = hsv_to_bgr_float64(hsv_img)
    return adjusted_bgr_img

def apply_ccm(img, ccm):
    """
    使用颜色校正矩阵增强绿色
    :param img: 输入的 BGR 图像，值范围为 [0, 1]
    :param ccm: 颜色校正矩阵 (3x3)
    :return: 颜色校正后的图像
    """
    corrected_img = img @ ccm.T  # 应用颜色校正矩阵
    return np.clip(corrected_img, 0, 1)  # 限制范围在 [0, 1]


ccm = np.array([[2.01, -0.56, -0.45],  
                [-0.2, 1.87, -0.67],  
                [-0.05, -0.85, 1.9]]) 

"""把归一化的浮点数线性缩放到 0～255,：转换成无符号 8 位整数,落到标准的图像格式"""
def postprocess(input):
    '''
    input: 
        类型 float32
        取值范围 (0,1)
        拜耳模式 rggb
        C通道顺序 RGGB  (H/2,W/2,C)
    output:
        类型 uint8
        取值范围 (0,255)
        颜色排列 BGR
        数据形状 HWC
    '''
    input = unpack(input) # 把 4 通道重新铺成原始的 Bayer 网格，后续 demosaic、白平衡等步骤在 RAW 帧空间域继续处理。
    # print(input.shape) #(1080, 1920)
    out_img = demosaic_gradient(input, pattern='rggb') # demosaic
    # print(out_img.shape) #(1080, 1920, 3)
    out_img = np.clip(out_img, 0, 1)
    out_img = white_balance_1(out_img) # wb
    out_img = np.clip(out_img, 0, 1)
    # out_img = gamma_h(out_img)
    out_img = np.power(out_img, 1 / 2.2) # gamma #非线性的亮度调整,人眼对暗部变化非常敏感
    out_img = np.clip(out_img, 0, 1)[..., ::-1]
    #out_img = multiScaleSharpen(out_img, 2, 1.2)
    # out_img = hdrSharpen(out_img, 1.8, 0.5) # sharpen
    #out_img = usmSharpen(out_img)
    # out_img = apply_ccm(out_img, ccm)
    # out_img = adjust_brightness_yuv(out_img, 0.01)
    # out_img = adjust_contrast_yuv(out_img, 1.8)
    # out_img = adjust_saturation_yuv(out_img, 1.8)
    # out_img = msd
    # b(out_img)
    # out_img = out_img * 2
    output = (out_img * 255).astype(np.uint8) # 这行相当于把处理流程中的浮点图像收尾，落到标准的图像格式
    ''' 把归一化的浮点数线性缩放到 0～255,：转换成无符号 8 位整数，便于 cv2.imwrite 保存 JPEG,'''
    # print(output.shape) #(1080, 1920, 3)
    return output


def show_rggb(out_img, name='out'):
    out_img = unpack(out_img.transpose(1, 2, 0))
    out_img = np.clip(out_img, 0.00001, 1)
    out_img = demosaic_gradient(out_img, pattern='rggb')
    out_img = np.clip(out_img, 0, 1)
    out_img = white_balance_1(out_img)
    out_img = np.power(out_img, 1 / 2.2)
    out_img = np.clip(out_img, 0, 1)[..., ::-1]
    out_img = (out_img * 255).astype(np.uint8)

    cv2.imshow(name, out_img)
    if 27 == cv2.waitKey(0):
        exit(0)
