import numpy as np
import cv2
import matplotlib.pyplot as plt

# 讀取陰影干擾的棋盤圖
image_path = 'checkerboard1024-shaded.tif'
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# 自己實作高斯濾波器
def gaussian_kernel(size, sigma):
    """生成自定義高斯濾波器"""
    kernel = np.zeros((size, size), np.float32)
    center = size // 2
    sum_val = 0  # 用來正規化濾波核
    
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            sum_val += kernel[i, j]
    
    # 將高斯核進行歸一化
    kernel /= sum_val
    return kernel

def apply_filter(image, kernel):
    """將自定義濾波器應用到圖像 (使用2D卷積)"""
    # 濾波器大小
    k_size = kernel.shape[0]
    # 用零填充邊界
    pad_size = k_size // 2
    padded_image = np.pad(image, ((pad_size, pad_size), (pad_size, pad_size)), mode='constant')
    
    # 濾波後的圖像
    filtered_image = np.zeros_like(image, dtype=np.float32)
    
    # 卷積操作
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded_image[i:i+k_size, j:j+k_size]
            filtered_image[i, j] = np.sum(region * kernel)
    
    return filtered_image

# 可調參數
sigma = 128 # 高斯核的標準差 30
kernel_size = 512  # 高斯核的大小 (應該是奇數)

# 生成自定義的高斯濾波器
gaussian_kernel = gaussian_kernel(kernel_size, sigma)

# 使用自定義的高斯濾波器來提取陰影圖案
shading_pattern = apply_filter(image, gaussian_kernel)

# 校正圖像
corrected_image = image - shading_pattern + np.mean(shading_pattern)
# corrected_image = image + shading_pattern 
# 確保像素值在有效範圍 [0, 255] 內
corrected_image = np.clip(corrected_image, 0, 255).astype(np.uint8)

# 使用 subplot 顯示三張圖片：原始圖、陰影圖案、校正後的圖像
plt.figure(figsize=(18, 6))

# 原始圖像
plt.subplot(1, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image with Shaded Pattern Noise')
plt.axis('off')

# 提取的陰影圖案
plt.subplot(1, 3, 2)
plt.imshow(shading_pattern, cmap='gray')
plt.title('Extracted Shading Pattern (Manual Gaussian Filter)')
plt.axis('off')

# 校正後的圖像
plt.subplot(1, 3, 3)
plt.imshow(corrected_image, cmap='gray')
plt.title('Corrected Image Without Shading Noise')
plt.axis('off')

plt.tight_layout()
plt.show()

# 保存校正後的圖像
cv2.imwrite('checkerboard1024-corrected.tif', corrected_image)
