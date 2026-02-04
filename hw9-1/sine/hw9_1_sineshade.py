import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift
from skimage import io, color

# 读取影像
image = io.imread('text-sineshade.tif')
if len(image.shape) > 2:
    image = color.rgb2gray(image)  # 确保是灰度图像

# 进行 FFT 转换
f_transform = fft2(image)
f_transform_shifted = fftshift(f_transform)  # 转换到中心化频谱
magnitude_spectrum = np.log(np.abs(f_transform_shifted) + 1)

# 设计频率滤波器
rows, cols = image.shape
crow, ccol = rows // 2, cols // 2  # 频谱中心

# 创建滤波器遮罩
filter_mask = np.ones((rows, cols), dtype=np.float64)

# 噪声的频宽和方向 (可以调节这些参数)
noise_bandwidth = 30  # 噪声的宽度
angle = 90  # 角度，单位为度

# 将角度转换为弧度
theta = np.deg2rad(angle)

# 创建一个带阻滤波器
for x in range(rows):
    for y in range(cols):
        # 计算频率坐标
        u = x - crow
        v = y - ccol
        # 计算到中心的距离
        distance = np.sqrt(u**2 + v**2)
        # 计算角度
        current_angle = np.arctan2(v, u)
        # 检查是否在干扰方向范围内
        if abs(current_angle - theta) < np.deg2rad(10) or abs(current_angle + theta) < np.deg2rad(10):
            if distance < noise_bandwidth:
                filter_mask[x, y] = 0

# 应用滤波器
f_transform_filtered = f_transform_shifted * filter_mask

# 逆 FFT 转回空间域
f_ishift = np.fft.ifftshift(f_transform_filtered)
f_ishift = np.fft.ifft2(f_ishift)
f_ishift = np.abs(f_ishift).astype(np.uint8)

# 显示结果
plt.figure(figsize=(10, 8))

# 原始影像
plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')

# 频谱图
plt.subplot(2, 2, 2)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT Magnitude Spectrum')

# 滤波后的影像
plt.subplot(2, 2, 3)
plt.imshow(f_ishift, cmap='gray')
plt.title('Filtered Image')

# 显示滤波器的遮罩
plt.subplot(2, 2, 4)
plt.imshow(filter_mask, cmap='gray')
plt.title('Filter Mask')

plt.tight_layout()
plt.show()