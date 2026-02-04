import cv2  
import numpy as np
from matplotlib import pyplot as plt

img = cv2.imread('aerial_view.tif', 0)

# Apply histogram equalization
img_eq = cv2.equalizeHist(img)

# Calculate the histogram of the equalized image
hist_eq = cv2.calcHist([img_eq], [0], None, [256], [0, 256])

# Plot the image
plt.subplot(121)
plt.imshow(img_eq, cmap='gray')
plt.title('Aerial View.tif (Equalized)')
plt.xticks([]), plt.yticks([])

# Plot the histogram
plt.subplot(122)
# plt.plot(hist_eq, color='black')
plt.bar(range(256), hist_eq.flatten(), width=1.0, color='black')

plt.title('Histogram (Equalized)')
plt.xlim([0, 256])
plt.grid()

# Show the plots
plt.show()

