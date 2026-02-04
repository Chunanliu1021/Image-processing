from PIL import Image
import pytesseract
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 圖片檔案的路徑
image_path = "text-broken.tif"

# 使用 OpenCV 打開圖片
image = cv2.imread(image_path)

# 將圖片轉換為灰階
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 應用膨脹
kernel = np.ones((5, 5), np.uint8)  # 定義核尺寸
dilated_image = cv2.dilate(gray_image, kernel, iterations=1)

# 應用侵蝕
processed_image = cv2.erode(dilated_image, kernel, iterations=1)

# 將處理過的圖片暫時保存以進行 OCR
processed_image_path = "processed_image.png"
cv2.imwrite(processed_image_path, processed_image)

# 使用 pytesseract 進行 OCR
extracted_text = pytesseract.image_to_string(processed_image)

# 輸出提取的文本
output_file = "text-broken.txt"
with open(output_file, "w", encoding="utf-8") as file:
    file.write(extracted_text)

print("文本提取完成。輸出已保存至:", output_file)

# 可視化膨脹和侵蝕結果
plt.figure(figsize=(10, 8))

# 原始灰階圖
plt.subplot(1, 3, 1)
plt.title('original')
plt.imshow(gray_image, cmap='gray')
plt.axis('off')

# 膨脹圖
plt.subplot(1, 3, 2)
plt.title('dialated')
plt.imshow(dilated_image, cmap='gray')
plt.axis('off')

# 侵蝕圖
plt.subplot(1, 3, 3)
plt.title('eroded')
plt.imshow(processed_image, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()