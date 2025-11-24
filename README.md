# SCUNet
图像去噪，SCUNet复现
pip install opencv-python
pip install numpy matplotlib pillow scikit-image
pip install "numpy==1.24.3"
pip install thop
pip install einops
pip install timm==0.6.12

1、测试预训练模型性能-彩色高斯噪声
python main_download_pretrained_models.py --models "SCUNet" --model_dir "model_zoo"

测试高斯噪声
python main_test_scunet_color_gaussian.py --model_name scunet_color_25 --noise_level_img 25 --testset_name bsd68

测试真实噪声
python main_test_scunet_real_application.py --model_name scunet_color_real_psnr --testset_name real3

2、作者训练了8个模型。3个黑白，3个彩色加了高斯噪声。2个真实场景(添加多种噪声)(分别针对psnr和感知优化tricks)

python .\main_train_scunet_color_gaussian.py 训练代码
python main_test_scunet_color_gaussian.py --model_name best-200epoch --noise_level_img 25 --testset_name bsd68

3、训练彩色高斯