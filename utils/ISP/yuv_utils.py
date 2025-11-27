import numpy as np

def bayer_transfer(data,input_pattern='YYYYVUVU',output_pattern='UYVY',shape=(1080,1920)):
    if input_pattern == output_pattern:
        data = np.reshape(data, shape)
        return data
    elif input_pattern == "YYYYVUVU" and output_pattern == "UYVY":
        output_data = np.zeros([shape[0] // 2, shape[1] * 2])
        data = np.reshape(data, shape)
        yyyy_data = data[:shape[0] // 2, :]
        vuvu_data = data[shape[0] // 2:, :]
        y1 = yyyy_data[:, 0::2]
        y2 = yyyy_data[:, 1::2]
        v = vuvu_data[:, 0::2]
        u = vuvu_data[:, 1::2]
        output_data[:, 0::4] = u
        output_data[:, 1::4] = y1
        output_data[:, 2::4] = v
        output_data[:, 3::4] = y2
        return output_data
    elif input_pattern == "YUYV_GAC" and output_pattern == "UYVY":
        output_data = np.zeros([shape[0] // 2, 1920 * 2])
        data = np.reshape(data, [shape[0] // 2, shape[1] * 2])[:, 0:1920*2]
        y1 = data[:, 0::4]  # YUYV排列
        y2 = data[:, 2::4]
        u = data[:, 1::4]
        v = data[:, 3::4]
        output_data[:, 0::4] = u #
        output_data[:, 1::4] = y1
        output_data[:, 2::4] = v
        output_data[:, 3::4] = y2
        print(data.shape)
        return output_data
    elif input_pattern == "YYUV" and output_pattern == "UYVY":
        data = np.reshape(data, shape)
        output_data = np.zeros([shape[0], shape[1]])
        y1 = data[:, 0::4]
        y2 = data[:, 1::4]
        u = data[:, 2::4]
        v = data[:, 3::4]
        output_data[:, 0::4] = u
        output_data[:, 1::4] = y1
        output_data[:, 2::4] = v
        output_data[:, 3::4] = y2
        print(data.shape)
        return output_data
    elif input_pattern == "VYUY" and output_pattern == "UYVY":
        output_data = np.zeros([shape[0] // 2, shape[1] * 2])
        data = np.reshape(data, output_data.shape)
        y1 = data[:, 1::4]
        y2 = data[:, 3::4]
        u = data[:, 2::4]
        v = data[:, 0::4]
        output_data[:, 0::4] = u
        output_data[:, 1::4] = y1
        output_data[:, 2::4] = v
        output_data[:, 3::4] = y2
        print(data.shape)
        return output_data
    elif input_pattern == "YUYV" and output_pattern == "UYVY":
        output_data = np.zeros([shape[0] // 2, shape[1] * 2])
        data = np.reshape(data, output_data.shape)
        y1 = data[:, 0::4]
        y2 = data[:, 2::4]
        u = data[:, 1::4]
        v = data[:, 3::4]
        output_data[:, 0::4] = u
        output_data[:, 1::4] = y1
        output_data[:, 2::4] = v
        output_data[:, 3::4] = y2
        print(data.shape)
        return output_data
    return None

def yuv422_to_yuv444(yuv_img):
    """ （yyuv4通道【1300,960,4】）将YUV 4:2:2转换为YUV 4:4:4格式 """
    """ YYUV->YUV+YUV 4->6。1个YYUV(4通道)->2个YUV(3通道)"""
    height, width, _ = yuv_img.shape
    y1 = yuv_img[:, :, 0]  # 提取亮度分量
    y2 = yuv_img[:, :, 1]
    u = yuv_img[:, :, 2]
    v = yuv_img[:, :, 3]
    # 对uv分量做上采样
    out = np.zeros([height, width * 2, 3]) # 【1300，1920,3】
    out[..., ::2,0] = y1 #把y1放进去，
    out[..., 1::2, 0] = y2
    out[..., ::2,1] = u
    out[..., 1::2, 1] = u
    out[..., ::2,2] = v
    out[..., 1::2, 2] = v

    return out

def yuv_to_bgr(img, sampling_format="422"):
    """
    input:(1300, 960, 4),
    手动将 YUV 图像转换回 BGR 色彩空间。
    假设输入 img 的值范围为 Y [0, 1]，U 和 V [0, 1]

    从摄像头或文件读入的 YUV 图像（归一化到 0–1） 转换成 BGR 图像（范围 0–255，uint8）
    """
    # pack后：shape=(1300, 960, 4), range=[0.1216, 0.8745], dtype=float64
    # 定义逆转换矩阵。这个矩阵来源于标准 BT.601 YUV→RGB 转换公式
    inverse_matrix = np.array([[1.000, 2.03211, 0.000],
                               [1.000, -0.39465, -0.58060],
                               [1.000, 0.000, 1.13983]], dtype=np.float64) # 矩阵本身是标准的 YUV → RGB 转换矩阵（按 R、G、B 顺序）,后面是转置

    # 调整 U 和 V 的范围回到 [-0.5, 0.5]
    # (1300, 960, 4),
    if sampling_format == "422":
        """ YYUV->YUV+YUV 4->6。1个YYUV(4通道)->2个YUV(3通道)"""
        img = yuv422_to_yuv444(img)
        # print(img.shape) #(1300, 1920, 3)

    img = img.copy()
    img[..., 1:] -= 0.5
    # 这里 img 的形状是 [height, width, 3]，其中 img[..., 0] 是 Y，img[..., 1] 是 U，img[..., 2] 是 V。

    # 执行矩阵运算 矩阵相乘(对于(0,0)像素点，YUV=（Y,U,V）一行3列，inverse_matrix.T（3,3） 得到（1,3）BGR)
    bgr_img = img @ inverse_matrix.T # YUV-->BGR
    # print(bgr_img.shape) (1300, 1920, 3)
    return np.clip(bgr_img, 0, 1)  # 确保值在 [0, 1] 范围内

def pack(input_img,pattern='uyvy'):
    if len(input_img.shape) < 3:
        im = np.expand_dims(input_img, axis=2)
    if pattern == "uyvy": #处理列
        u = im[:, 0::4, :] # 把列拼成通道
        y1 = im[:, 1::4, :]
        v = im[:, 2::4, :]
        y2 = im[:, 3::4, :]
        out = np.concatenate((y1,y2,u,v), axis=2)
    return out

def postprocess(input,sampling_format='422'):
    '''
    input:
        类型 float32
        取值范围 (0,1)
        拜耳模式 YYUV (1300,W/4,4)
 # YUV422都在一行，每4个值，表示2个像素。YYUV4个值--》YUV+YUV6个值。(1300,3840)-->(1300,W/2,3)。
    output:
        类型 uint8
        取值范围 (0,255)
        颜色排列 BGR
        数据形状 HWC (1300,W/2,3)
         YUV-->BGR
    '''
    """ YYUV->YUV+YUV 4->6。1个YYUV(4通道)->2个YUV(3通道)"""
    # pack后：shape=(1300, 960, 4), range=[0.1216, 0.8745], dtype=float64
    bgr_img = yuv_to_bgr(input,sampling_format=sampling_format)
    print(f"yuv_to_bgr后：shape={bgr_img.shape}, "
          f"range=[{bgr_img.min():.4f}, {bgr_img.max():.4f}], "
          f"dtype={bgr_img.dtype}")
    # yuv_to_bgr后：shape = (1300, 1920, 3), range = [0.0653, 0.9901], dtype = float64

    output = (bgr_img * 255).astype(np.uint8)
    return output