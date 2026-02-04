import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from skimage import io, color

# Load the image
image_path = 'car-moire-pattern.tif'
image = io.imread(image_path)

# Perform FFT and shift the zero frequency component to the center
fft_image = fftshift(fft2(image))

# Design a filter (notch filter to remove moire frequencies)
def notch_filter(shape, cutoff_radius, notch_centers):
    P, Q = shape
    filter_ = np.ones((P, Q))
    for center in notch_centers:
        for u in range(P):
            for v in range(Q):
                D = np.sqrt((u - center[0])**2 + (v - center[1])**2)
                if D < cutoff_radius:
                    filter_[u, v] = 0
    return filter_

# Create notch filter with corrected coordinates
filter_1 = notch_filter(fft_image.shape, 3, [(44, 55), (39, 112)])  # Swapped
filter_2 = notch_filter(fft_image.shape, 5, [(85, 55), (81, 112)])  # Swapped
filter_3 = notch_filter(fft_image.shape, 5, [(166, 58), (162, 114)])  # Swapped
filter_4 = notch_filter(fft_image.shape, 3, [(207, 58), (203, 114)])  # Swapped
filter_5 = notch_filter(fft_image.shape, 6, [(123, 85), (-5,-5)])  # Swapped

# Apply the filter
filtered_fft_image = fft_image * filter_1 * filter_2 * filter_3 * filter_4 * filter_5

# Perform the inverse FFT to reconstruct the image
filtered_image = np.real(ifft2(ifftshift(filtered_fft_image)))

# Create a 2x2 subplot to show original, FFT, filtered FFT, and final image
plt.figure(figsize=(10, 10))

# Original image
plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

# FFT magnitude spectrum
plt.subplot(2, 2, 2)
plt.imshow(np.log(1 + np.abs(fft_image)), cmap='gray')
plt.title('FFT Magnitude Spectrum')
plt.axis('off')

# Filtered FFT spectrum
plt.subplot(2, 2, 3)
plt.imshow(np.log(1 + np.abs(filtered_fft_image)), cmap='gray')
plt.title('Filtered FFT Spectrum')
plt.axis('off')

# Final filtered image
plt.subplot(2, 2, 4)
plt.imshow(filtered_image, cmap='gray')
plt.title('Filtered Image (Moiré Pattern Reduced)')
plt.axis('off')

# Show the plot
plt.tight_layout()
plt.show()
