import os
import numpy as np
from numpy.fft import fft2, ifft2
import matplotlib.pyplot as plt
import cv2

# 9.21: Wiener Filtering for Degraded Images

def get_motion_psf(shape, angle, length):
    """
    Generates a Point Spread Function (PSF) for motion blur.
    Args:
        shape: Tuple indicating the size of the PSF.
        angle: Angle of motion in degrees.
        length: Length of motion blur.
    Returns:
        Normalized PSF as a numpy array.
    """
    x_center = (shape[0] - 1) / 2
    y_center = (shape[1] - 1) / 2
    sin_val = np.sin(angle * np.pi / 180)
    cos_val = np.cos(angle * np.pi / 180)
    psf = np.zeros(shape)

    for i in range(length):
        x_offset = round(sin_val * i)
        y_offset = round(cos_val * i)
        psf[int(x_center - x_offset), int(y_center + y_offset)] = 1

    return psf / psf.sum()  # Normalize the PSF

def apply_motion_blur(image, psf, epsilon):
    """
    Applies motion blur to an image using the given PSF.
    Args:
        image: Input image as a numpy array.
        psf: Point Spread Function for the motion blur.
        epsilon: Small value to avoid division by zero.
    Returns:
        Blurred image as a numpy array.
    """
    fft_image = fft2(image)
    fft_psf = fft2(psf) + epsilon
    blurred_image = ifft2(fft_image * fft_psf)
    return np.abs(np.fft.fftshift(blurred_image))

def inverse_filter(image, psf, epsilon):
    """
    Applies inverse filtering to restore a blurred image.
    Args:
        image: Blurred image as a numpy array.
        psf: Point Spread Function used for blurring.
        epsilon: Small value to avoid division by zero.
    Returns:
        Restored image as a numpy array.
    """
    fft_image = fft2(image)
    fft_psf = fft2(psf) + epsilon
    restored_image = ifft2(fft_image / fft_psf)
    return np.abs(np.fft.fftshift(restored_image))

def wiener_filter(image, psf, epsilon, k=0.01):
    """
    Applies Wiener filtering to restore a blurred image.
    Args:
        image: Blurred image as a numpy array.
        psf: Point Spread Function used for blurring.
        epsilon: Small value to avoid division by zero.
        k: Noise-to-signal power ratio.
    Returns:
        Restored image as a numpy array.
    """
    fft_image = fft2(image)
    fft_psf = fft2(psf) + epsilon
    fft_wiener = np.conj(fft_psf) / (np.abs(fft_psf)**2 + k)
    restored_image = ifft2(fft_image * fft_wiener)
    return np.abs(np.fft.fftshift(restored_image))

# Load the original image in grayscale
image_path = "origin_dip.png"
image = cv2.imread(image_path, 0)
height, width = image.shape[:2]

# Apply motion blur
psf = get_motion_psf((height, width), angle=-45, length=80)  # PSF for motion blur
blurred_image = apply_motion_blur(image, psf, epsilon=1e-6)  # Create blurred image

# Apply inverse filter and Wiener filter
inverse_filtered = inverse_filter(blurred_image, psf, epsilon=1e-6)
wiener_filtered = wiener_filter(blurred_image, psf, epsilon=1e-6)

# Display results
plt.figure(figsize=(10, 6))
plt.subplot(131), plt.title("Blurred Image"), plt.axis('off'), plt.imshow(blurred_image, cmap='gray')
plt.subplot(132), plt.title("Inverse Filter"), plt.axis('off'), plt.imshow(inverse_filtered, cmap='gray')
plt.subplot(133), plt.title("Wiener Filter"), plt.axis('off'), plt.imshow(wiener_filtered, cmap='gray')
plt.tight_layout()
plt.show()
