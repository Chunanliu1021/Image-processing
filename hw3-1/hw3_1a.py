import cv2
import numpy as np
from matplotlib import pyplot as plt

# Read the image in grayscale mode
img = cv2.imread('aerial_view.tif', 0)

# Check if the image was successfully loaded
if img is None:
    raise FileNotFoundError("The image file 'aerial_view.tif' was not found.")

# Calculate the histogram
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

# Plot the image
plt.subplot(121)
plt.imshow(img, cmap='gray')
plt.title('Aerial View.tif')
plt.xticks([]), plt.yticks([])

# Plot the histogram
plt.subplot(122)
# plt.plot(hist, color='black')
plt.bar(range(256), hist.flatten(), width=1.0, color='black')

plt.title('Histogram')
plt.xlim([0, 256])
# plt.bar(range(256), hist.flatten(), width=1.0, color="b") 
plt.grid()

# Show the plots
plt.show()