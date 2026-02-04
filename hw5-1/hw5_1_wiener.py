import numpy as np
from numpy.fft import fft2, ifft2
from scipy.signal import gaussian, convolve2d
import matplotlib.pyplot as plt
import cv2

def wiener_filter(img, kernel, K):
    """
    Apply Wiener filtering to an image.
    :param img: Input grayscale image.
    :param kernel: Filter kernel.
    :param K: Noise-to-signal power ratio.
    :return: Filtered image.
    """
    # Normalize the kernel
    kernel /= np.sum(kernel)
    
    # Perform Fourier Transform on the image and kernel
    img_fft = fft2(img)
    kernel_fft = fft2(kernel, s=img.shape)
    
    # Compute Wiener filter
    kernel_fft = np.conj(kernel_fft) / (np.abs(kernel_fft) ** 2 + K)
    filtered_fft = img_fft * kernel_fft
    
    # Inverse Fourier Transform to get the filtered image
    filtered_img = np.abs(ifft2(filtered_fft))
    return filtered_img

def gaussian_kernel(kernel_size):
    """
    Generate a 2D Gaussian kernel.
    :param kernel_size: Size of the kernel (square).
    :return: 2D Gaussian kernel.
    """
    h = gaussian(kernel_size, kernel_size / 3).reshape(kernel_size, 1)
    h = np.dot(h, h.T)  # Outer product to create 2D kernel
    h /= np.sum(h)  # Normalize the kernel
    return h

if __name__ == '__main__':
    # Load the image and convert it to grayscale
    image_path = 'Fig5.25.jpg'
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Apply Wiener filter
    kernel_size = 3  # Gaussian kernel size
    K = 50  # Noise-to-signal power ratio
    kernel = gaussian_kernel(kernel_size)
    filtered_image = wiener_filter(image, kernel, K)

    # for K in [1, 5, 10, 20]:  # 調整 K 值
    #     for kernel_size in [3, 5, 7]:  # 調整 kernel_size
    #         kernel = gaussian_kernel(kernel_size)
    #         filtered_image = wiener_filter(image, kernel, K)

    #         plt.figure(figsize=(6, 6))
    #         plt.imshow(filtered_image, cmap='gray')
    #         plt.title(f'Kernel Size: {kernel_size}, K: {K}')
    #         plt.axis('off')
    #         plt.show()

    # Display the filtered image
    plt.figure(figsize=(6, 6))
    plt.imshow(filtered_image, cmap='gray')
    plt.title('Wiener Filter Applied')
    plt.axis('off')
    plt.show()
