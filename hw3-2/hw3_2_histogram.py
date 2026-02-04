import cv2
import numpy as np

# Load the image and convert to grayscale
img_1 = cv2.imread('test.png', cv2.IMREAD_GRAYSCALE)
img_1 = img_1.astype(np.float64)

# Get the dimensions of the image
m1, n1 = img_1.shape

# Initialize the output image with zeros
outp_img = np.zeros((m1, n1))

# Copy the borders of the input image to the output image
outp_img[0, :] = img_1[0, :]
outp_img[m1-1, :] = img_1[m1-1, :]
outp_img[:, 0] = img_1[:, 0]
outp_img[:, n1-1] = img_1[:, n1-1]

# Calculate mean and variance of the entire image
m = round(np.mean(img_1))
var_img = round(np.sqrt(np.var(img_1)))

# Constants
k0 = 0.05
k1 = 0.8
k2 = 0
k3 = 0.1
'''
k0 和 k1：這兩個參數控制局部平均值相對於全局平均值的範圍。當局部平均值在這個範圍內時，像素才會被增強。範圍太小，會導致大部分區域不被增強；範圍太大，則會過度增強，可能會失去細節。
調整建議：你可以增加 k1 和減小 k0 來擴大範圍，讓更多區域的像素被增強。

k2 和 k3：這兩個參數控制局部標準差相對於全局標準差的範圍。這影響了影像中局部對比度較大的區域（如邊緣）的增強。類似地，範圍太小會讓增強效果侷限在少數區域，範圍太大則會導致噪聲也被增強。
調整建議：如果想讓對比度高的區域（如邊緣）被更多地增強，應減小 k2 或增加 k3。
'''
# Maximum pixel intensity value
max_img = np.max(img_1)

# Loop through the image excluding the borders
for i in range(1, m1-1):
    for j in range(1, n1-1):
        # Compute the local mean (mS) and local standard deviation (varS)
        neighborhood = img_1[i-1:i+2, j-1:j+2].flatten()
        mS = np.mean(neighborhood)
        varS = np.sqrt(np.var(neighborhood))
        max_neibor = np.max(neighborhood)

        # Calculate C value
        C = round(max_img / max_neibor)

        # Apply the conditions
        if (k0 * m <= mS <= k1 * m) and (k2 * var_img <= varS <= k3 * var_img):
            outp_img[i, j] = round(C * img_1[i, j])
        else:
            outp_img[i, j] = img_1[i, j]

# Display the output image
cv2.imshow('Output Image', outp_img.astype(np.uint8))
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite('output_image.jpg', outp_img.astype(np.uint8))
