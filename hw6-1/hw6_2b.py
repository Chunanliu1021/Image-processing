import cv2
import numpy as np
import matplotlib.pyplot as plt

# 讀取影像
image = cv2.imread('Visual_resolution.jpg')
if image is None:
    raise FileNotFoundError("Image file not found!")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 轉換為 RGB 格式

# 分離 R、G、B 通道
R, G, B = image[:, :, 0], image[:, :, 1], image[:, :, 2]

# 計算每個通道的梯度
grad_x_r = cv2.Sobel(R, cv2.CV_64F, 1, 0, ksize=3)
grad_y_r = cv2.Sobel(R, cv2.CV_64F, 0, 1, ksize=3)
grad_r = np.sqrt(grad_x_r**2 + grad_y_r**2)
grad_r = cv2.normalize(grad_r, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

grad_x_g = cv2.Sobel(G, cv2.CV_64F, 1, 0, ksize=3)
grad_y_g = cv2.Sobel(G, cv2.CV_64F, 0, 1, ksize=3)
grad_g = np.sqrt(grad_x_g**2 + grad_y_g**2)
grad_g = cv2.normalize(grad_g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

grad_x_b = cv2.Sobel(B, cv2.CV_64F, 1, 0, ksize=3)
grad_y_b = cv2.Sobel(B, cv2.CV_64F, 0, 1, ksize=3)
grad_b = np.sqrt(grad_x_b**2 + grad_y_b**2)
grad_b = cv2.normalize(grad_b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# 計算整體梯度影像
gradient_magnitude = np.sqrt(grad_r.astype(np.float32)**2 + 
                             grad_g.astype(np.float32)**2 + 
                             grad_b.astype(np.float32)**2)
gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# 新增第六張圖：RGB梯度影像相加
combined_gradient = cv2.add(cv2.add(grad_r, grad_g), grad_b)

difference_image = cv2.subtract(combined_gradient, gradient_magnitude)

plt.figure(figsize=(15, 10))

plt.subplot(3, 3, 1)
plt.imshow(grad_r, cmap='gray')
plt.title('Gradient - Red Channel')
plt.axis('off')

plt.subplot(3, 3, 2)
plt.imshow(grad_g, cmap='gray')
plt.title('Gradient - Green Channel')
plt.axis('off')

plt.subplot(3, 3, 3)
plt.imshow(grad_b, cmap='gray')
plt.title('Gradient - Blue Channel')
plt.axis('off')

plt.subplot(3, 3, 7)
plt.imshow(image)
plt.title('Original RGB Image')
plt.axis('off')

plt.subplot(3, 3, 5)
plt.imshow(gradient_magnitude, cmap='gray')
plt.title('Gradient Image in RGB Space')
plt.axis('off')

plt.subplot(3, 3, 4)
plt.imshow(combined_gradient, cmap='gray')
plt.title('Combined Gradient (R+G+B)')
plt.axis('off')

plt.subplot(3, 3, 6)
plt.imshow(difference_image, cmap='gray')
plt.title('Difference Image (R+G+B - Gradient)')
plt.axis('off')

plt.tight_layout()
plt.savefig('gradient_analysis_subplot_b.png', dpi=300)  # 保存為高分辨率的圖像文件

plt.show()
