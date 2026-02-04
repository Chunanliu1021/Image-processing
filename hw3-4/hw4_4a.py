import cv2
import numpy as np
import matplotlib.pyplot as plt

# 參數設定
laplacian_ksize = 1  # Laplacian 內核大小
sobel_ksize = 3  # Sobel 內核大小
gaussian_ksize = (5, 5)  # Gaussian 平滑內核大小
highboost_k = 0.2  # Highboost 係數

# Step 1: 讀取圖像
image = cv2.imread('Bodybone.bmp', cv2.IMREAD_GRAYSCALE)

# Step 2: Laplacian 過濾器 (Laplacian Mask)
laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=laplacian_ksize)
laplacian_abs = cv2.convertScaleAbs(laplacian)

# Step 3: Laplacian 過濾圖像
laplacian_filtered = cv2.add(image, laplacian_abs)

# Step 4: Sobel 邊緣檢測
sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=sobel_ksize)
sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=sobel_ksize)
sobel_edges = np.sqrt(sobel_x**2 + sobel_y**2)
sobel_edges = cv2.convertScaleAbs(sobel_edges)

# Step 5: 平滑 Sobel 結果
smooth_sobel = cv2.GaussianBlur(sobel_edges, gaussian_ksize, 0)

# Step 6: 計算 Exc Mask (結合 Laplacian 和 Sobel)
sharpen = cv2.add(image, laplacian_abs)
exc_mask = sharpen / 255 * smooth_sobel / 255  # 確保值在 0-1 範圍內
exc_mask = cv2.normalize(exc_mask, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)  # 正規化並轉換為 uint8

# Step 7: Exc Sharpen (與原始圖像結合)
exc_sharpen = cv2.add(image, exc_mask)

# Step 8: 最終 Highboost 增強輸出
final_output = cv2.addWeighted(exc_sharpen, 1 + highboost_k, laplacian_abs, highboost_k, 0)

# 顯示圖像
fig, axes = plt.subplots(2, 4, figsize=(15, 10))

# 1. 原始圖像
axes[0, 0].imshow(image, cmap='gray')
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

# 2. Laplacian 過濾器 (Laplacian Mask)
axes[0, 1].imshow(laplacian_abs, cmap='gray')
axes[0, 1].set_title('Laplacian Mask')
axes[0, 1].axis('off')

# 3. Laplacian 過濾圖像
axes[0, 2].imshow(laplacian_filtered, cmap='gray')
axes[0, 2].set_title('Laplacian Filtered')
axes[0, 2].axis('off')

# 4. Sobel 邊緣檢測
axes[0, 3].imshow(sobel_edges, cmap='gray')
axes[0, 3].set_title('Sobel Filter')
axes[0, 3].axis('off')

# 5. 平滑 Sobel 結果
axes[1, 0].imshow(smooth_sobel, cmap='gray')
axes[1, 0].set_title('Smooth Sobel')
axes[1, 0].axis('off')

# 6. Exc Mask
axes[1, 1].imshow(exc_mask, cmap='gray')
axes[1, 1].set_title('Exc Mask')
axes[1, 1].axis('off')

# 7. Exc Sharpen
axes[1, 2].imshow(exc_sharpen, cmap='gray')
axes[1, 2].set_title('Exc Sharpen')
axes[1, 2].axis('off')

# 8. 最終 Highboost 增強結果
axes[1, 3].imshow(final_output, cmap='gray')
axes[1, 3].set_title('Final Output')
axes[1, 3].axis('off')

plt.tight_layout()
plt.show()

# 保存最終圖像
cv2.imwrite('final_output_bodybone.bmp', final_output)
