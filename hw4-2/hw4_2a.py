import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import fft2, ifft2, fftshift
from skimage import io, color

# 讀取影像
image = io.imread('astronaut-interference.tif')

# 進行 FFT 轉換
f_transform = fft2(image)
f_transform_shifted = fftshift(f_transform)  # 轉換到中心化頻譜
magnitude_spectrum = np.log(np.abs(f_transform_shifted) + 1)

# 設計頻率濾波器
# 在此設置帶阻濾波器參數，可調整位置和寬度以濾除噪聲
rows, cols = image.shape
crow, ccol = rows // 2, cols // 2  # 頻譜中心

# 建立濾波器的遮罩
filter_mask = np.ones((rows, cols), dtype=np.float64)

# 定義噪聲的頻率範圍，這是可以調整的參數
noise_bandwidth = 32  # 噪聲的頻寬 (可調整)
W = 13

# 在頻譜的中心周圍移除噪聲頻率
filter_mask[crow - noise_bandwidth-W:crow - noise_bandwidth+W, ccol - noise_bandwidth-W:ccol - noise_bandwidth+W] = 0
filter_mask[crow + noise_bandwidth-W:crow + noise_bandwidth+W, ccol + noise_bandwidth-W:ccol + noise_bandwidth+W] = 0

# 應用濾波器
f_transform_filtered = f_transform_shifted * filter_mask

# 逆 FFT 轉回空間域
f_ishift = np.fft.ifftshift(f_transform_filtered)
f_ishift = np.fft.ifft2(f_ishift)
f_ishift = np.abs(f_ishift).astype(np.uint8)

filtered_magnitude_spectrum = np.log(np.abs(f_transform_filtered) + 1)


# 顯示結果
plt.figure(figsize=(10, 8))

# 原始影像
plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')

# 頻譜圖
plt.subplot(2, 2, 2)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('FFT Magnitude Spectrum')

# 濾波後的影像
plt.subplot(2, 2, 3)
plt.imshow(f_ishift, cmap='gray')
plt.title('Filtered Image')

# 顯示濾波器的遮罩
plt.subplot(2, 2, 4)
plt.imshow(filter_mask, cmap='gray')
plt.title('Filter Mask')

plt.tight_layout()
plt.show()
