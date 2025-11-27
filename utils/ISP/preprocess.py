# -*- coding: utf-8 -*-
import numpy as np
import logging

def lens_shading_correction(raw, FOV):
    width = raw.shape[1]
    height = raw.shape[0]

    # 找出中心并计算外接圆半径。加0.5的原因：一般来说，真实的像素是方形的，而真正的图像中心是四个像素中间的间隙，而不是某个像素
    centerX = width / 2 + 0.5 - 1
    centerY = height / 2 + 0.5 - 1
    circumradius = (centerX ** 2 + centerY ** 2) ** 0.5

    # 求出所有点所在的视野（半）角对应程度
    # pure python, slow "for loop"
    # Old Method, relied on Numba to accelerate
    # for j in range(height):
    #     for i in range(width):
    #         if not more_precise:
    #             FOV_scale = (FOV / 2) * ((centerX - i) ** 2 + (centerY - j) ** 2) ** 0.5 / circumradius
    #         else:
    #             FOV_scale = 180 / np.pi * np.arctan(np.tan(np.pi / 180 * (FOV / 2)) * ((centerX - i) ** 2 + (centerY - j) ** 2) ** 0.5 / circumradius)
    #
    #         # 采用4次余弦因子增益，次方越大，纠正效果越强(具体函数，是根据图像对角线分布函数拟合的)
    #         lsc_factor = 1 / (np.cos(np.pi / 180 * FOV_scale)) ** 4
    #         raw[j, i] = raw[j, i] * lsc_factor

    # New Method, no more "for loop", don't relied on Numba
    x_points = (centerX - np.arange(0, width)) ** 2
    y_points = (centerY - np.arange(0, height)) ** 2

    x_grid = np.tile(x_points, [len(y_points), 1])
    y_grid = np.transpose(np.tile(y_points, [len(x_points), 1]))

    FOV_grid = 180 / np.pi * np.arctan(np.tan(np.pi / 180 * (FOV / 2)) * np.sqrt(x_grid + y_grid) / circumradius)
    lsc_grid = 1 / np.cos(np.pi / 180 * FOV_grid) ** 4

    # Apply correction coefficient
    # raw = lsc_grid * raw

    return lsc_grid


def gen_lsc_grid(h, w):
    data = np.ones((h, w))
    print(data.shape)
    coe = lens_shading_correction(data, 50)
    logging.info("coe.max=".format(np.max(coe)))
    logging.info("coe.min=".format(np.min(coe)))
    out = (coe * 4096).astype(np.uint16)
    return out

def bayer_transfer(data,input_pattern='rggb',output_pattern='grbg',shape=(1080,1920)):
    if input_pattern == output_pattern:
        return data
    elif input_pattern == "rggb" and output_pattern == "grbg":
        data = np.reshape(data, shape)
        data = data[...,1:-1]
        data = np.pad(data, ((0, 0), (0, 2)), 'edge')
        data = np.reshape(data, shape[0] * shape[1])
        return data
    elif input_pattern == "rggb" and output_pattern == "gbrg":
        # rggb 转 gbrg
        data = np.reshape(data, shape)
        data = data[1:-1, ...]
        data = np.pad(data, ((0, 2), (0, 0)), 'edge')
        data = np.reshape(data, shape[0] * shape[1])
        return data
    elif input_pattern == "grbg" and output_pattern == "gbrg":
        # GRBG 转 GBRG
        data = np.reshape(data, shape)
        data = data[1:-1, 1:-1]
        data = np.pad(data, ((0, 2), (0, 2)), 'edge')
        data = np.reshape(data, (shape[0]) * (shape[1]))
        return data
    elif input_pattern == "grbg" and output_pattern == "rggb":
        # grbg 转 rggb
        data = np.reshape(data, shape)
        data = data[..., 1:-1]
        data = np.pad(data, ((0, 0), (0, 2)), 'edge')
        data = np.reshape(data, shape[0] * shape[1])
        return data
    elif input_pattern == "bggr" and output_pattern == "gbrg":
        # bggr 转 gbrg
        data = np.reshape(data, shape)
        data = data[...,1:-1]
        data = np.pad(data, ((0, 0), (0, 2)), 'edge')
        data = np.reshape(data, shape[0] * shape[1])
        return data
    elif input_pattern == "bggr" and output_pattern == "rggb":
        # bggr 转 gbrg
        data = np.reshape(data, shape)
        data = data[1:-1, 1:-1]
        data = np.pad(data, ((0, 2), (0, 2)), 'edge')
        data = np.reshape(data, shape[0] * shape[1])
        return data
    return data

def rotate_180(img_raw,pattern='rggb',shape=(1080,1920)):
    # 抓拍图片需要旋转180°
    img_raw = np.reshape(img_raw, shape)
    if pattern == 'grbg':
        # 180度旋转后,由GRBG转为GBRG
        img_raw = img_raw[::-1, ::-1]
        #需要将GBRG转为GRBG
        img_raw = img_raw[1:-1, 1:-1]
        img_raw = np.pad(img_raw, ((0, 2), (0, 2)), 'edge')
        img_raw = np.reshape(img_raw, shape[0] * shape[1])
    elif pattern == 'rggb':
        # 180度旋转后,由RGGB转为BGGR
        img_raw = img_raw[::-1, ::-1]
        # 需要将GBRG转为GRBG
        img_raw = img_raw[1:-1, 1:-1]
        img_raw = np.pad(img_raw, ((0, 2), (0, 2)), 'edge')
        img_raw = np.reshape(img_raw, shape[0] * shape[1])
    elif pattern == 'bggr':
        # 180度旋转后,由BGGR转为RGGB
        img_raw = img_raw[::-1, ::-1]
        # 需要将RGGB转为bggr
        img_raw = img_raw[1:-1, 1:-1]
        img_raw = np.pad(img_raw, ((0, 2), (0, 2)), 'edge')
        img_raw = np.reshape(img_raw, shape[0] * shape[1])
    elif pattern == 'gbrg':
        # 180度旋转后,由GBRG转为GRBG
        img_raw = img_raw[::-1, ::-1]
        # 需要将GRBG转为GBRG
        img_raw = img_raw[1:-1, 1:-1]
        img_raw = np.pad(img_raw, ((0, 2), (0, 2)), 'edge')
        img_raw = np.reshape(img_raw, shape[0] * shape[1])
    return img_raw


def pack(data, pattern='rggb'):
    im = np.expand_dims(data, axis=2)
    img_shape = im.shape
    # print(img_shape) #(1080, 1920, 1)
    H = img_shape[0]
    W = img_shape[1]

    if pattern == 'rggb':
        # 通道分拆 (H,W,C) C通道顺序 RGGB  (H/2,W/2,4)
        out = np.concatenate((im[0:H:2, 0:W:2, :],
                              im[0:H:2, 1:W:2, :],
                              im[1:H:2, 0:W:2, :],
                              im[1:H:2, 1:W:2, :]), axis=2)
    elif pattern == 'bggr':
        # (H,W,C) C通道顺序 RGGB
        out = np.concatenate((im[1:H:2, 1:W:2, :],
                              im[1:H:2, 0:W:2, :],
                              im[0:H:2, 1:W:2, :],
                              im[0:H:2, 0:W:2, :]), axis=2)
    elif pattern == 'rgbg':
        out = np.concatenate((im[0:H:2, 0:W:2, :],
                              im[0:H:2, 1:W:2, :],
                              im[1:H:2, 1:W:2, :],
                              im[1:H:2, 0:W:2, :]), axis=2)
    elif pattern == 'grbg':
        out = np.concatenate((im[0:H:2, 1:W:2, :],
                              im[0:H:2, 0:W:2, :],
                              im[1:H:2, 1:W:2, :],
                              im[1:H:2, 0:W:2, :]), axis=2)
    elif pattern == 'gbrg':
        out = np.concatenate((im[1:H:2, 0:W:2, :],
                              im[0:H:2, 0:W:2, :],
                              im[1:H:2, 1:W:2, :],
                              im[0:H:2, 1:W:2, :]), axis=2)
    return out

def unpack(data):
    result = np.zeros([data.shape[0] * 2, data.shape[1] * 2])
    result[::2, ::2] = data[..., 0]
    result[::2, 1::2] = data[..., 1]
    result[1::2, ::2] = data[..., 2]
    result[1::2, 1::2] = data[..., 3]
    return result


def normalize(input,black_level=168):
    input = np.clip(input, black_level, 4095)
    input = (input - black_level) / (4095 - black_level)  # TODO 此处的处理与设备端的处理不一致，设备端没有减去黑电平,且最大值不一样
    return input

def transfer_pack(data,input_pattern='grbg',output_pattern='rggb'):
    if input_pattern == 'grbg':
        # 通道分拆 (H,W,C) C通道顺序 RGGB
        out = np.zeros([data.shape[1], data.shape[2], 4])
        out[:, :, 0] = data[1]
        out[:, :, 1] = data[0]
        out[:, :, 2] = data[2]
        out[:, :, 3] = data[3]
    else:
        out = np.zeros([data.shape[1], data.shape[2], 4])
        out[:, :, 0] = data[0]
        out[:, :, 1] = data[1]
        out[:, :, 2] = data[2]
        out[:, :, 3] = data[3]
    return out



def preprocess(input,shape=(1080, 1920),black_level=168,pattern='rggb',right_shift=True):
    if right_shift:
        input = input >> 4  # 右移，除以2^4=16
    input = np.clip(input, black_level, 4095) # 数值限定在区间 [black_level, 4095]
    input = (input - black_level) / (4095 - black_level) #0-1 # TODO 此处的处理与设备端的处理不一致，设备端没有减去黑电平,且最大值不一样
    input = np.clip(input, 0, 1) #加保险
    input_img = np.reshape(input, shape) #加保险 HW
    input_img = pack(input_img,pattern=pattern) # 'rggb' 通道分拆 (H,W,C) C通道顺序 RGGB  (H/2,W/2,4)
    return input_img


