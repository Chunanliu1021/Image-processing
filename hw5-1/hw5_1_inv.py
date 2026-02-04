import numpy as np
import cv2
from scipy.fftpack import fft2, ifft2, fftshift, ifftshift
import matplotlib.pyplot as plt

def gaussian_kernel(size, sigma):
    """
    Generate a 2D Gaussian kernel.
    :param size: Kernel size (square, size x size).
    :param sigma: Standard deviation of the Gaussian.
    :return: Gaussian kernel.
    """
    k = cv2.getGaussianKernel(size, sigma)
    return k @ k.T  # Outer product to create a 2D kernel

def apply_circular_filter(image_fft, kernel_fft, radius):
    """
    Apply a circular frequency filter to the Fourier-transformed image.
    :param image_fft: Fourier transform of the filtered image.
    :param kernel_fft: Fourier transform of the Gaussian kernel.
    :param radius: Radius of the circular filter in the frequency domain.
    :return: Filtered Fourier domain representation.
    """
    rows, cols = image_fft.shape
    filtered_fft = np.zeros_like(image_fft, dtype=complex)
    
    center_row, center_col = rows // 2, cols // 2
    for i in range(cols):
        for j in range(rows):
            di = i - center_col
            dj = j - center_row
            if di**2 + dj**2 <= radius**2:
                filtered_fft[j, i] = image_fft[j, i] / (kernel_fft[j, i] + 1e-10)  # Avoid division by zero
    
    return filtered_fft

# Load and preprocess the image
image_path = 'Fig5.25.jpg'
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
image = cv2.resize(image, (256, 256))  # Resize to 256x256

# Generate Gaussian kernel
kernel_size = 512  # Size of Gaussian kernel
sigma = 1  # Standard deviation of Gaussian
gaussian = gaussian_kernel(kernel_size, sigma)

# Apply circular filtering
filtered_image = cv2.filter2D(image, -1, gaussian, borderType=cv2.BORDER_WRAP)

# Fourier Transforms
image_fft = fftshift(fft2(filtered_image))  # Fourier transform of the filtered image
kernel_fft = fftshift(fft2(gaussian, image.shape))  # Fourier transform of the kernel

# Apply circular frequency filter
radius = 256  # Radius for frequency domain filtering
filtered_fft = apply_circular_filter(image_fft, kernel_fft, radius)

# Inverse Fourier Transform to get the restored image
restored_image = np.abs(ifft2(ifftshift(filtered_fft)))

# Display the restored image
plt.figure(figsize=(8, 8))
plt.imshow(restored_image, cmap='gray')
plt.title("Inverse Filtered Image")
plt.axis('off')
plt.show()
