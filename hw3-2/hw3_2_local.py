import cv2
import numpy as np

img = cv2.imread('test.png', cv2.IMREAD_GRAYSCALE)

# 初始化CLAHE (局部自適應直方圖均衡化) 增強方法
'''
clipLimit--控制增強的強度。值越大，對比度增強越明顯，但也可能引入更多噪聲。一般可以從 2.0 開始嘗試，並根據效果調整。
tileGridSize--決定局部區域的大小。較大的網格大小意味著對大區域進行增強，
              較小的網格大小意味著對局部細節進行增強。常見值是 (8, 8)，也可以根據圖像內容調整。
'''
clahe = cv2.createCLAHE(clipLimit=9.0, tileGridSize=(16, 16))

enhanced_img = clahe.apply(img)

cv2.imshow('Enhanced Image', enhanced_img)
cv2.imwrite('test_output.png', enhanced_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
