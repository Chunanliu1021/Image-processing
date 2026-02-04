import cv2
import numpy as np
import matplotlib.pyplot as plt

def load_image(image_path):
    """Load the image in grayscale."""
    return cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

def target_pdf(zq):
    """Define the target probability density function p(zq)."""
    return zq ** 0.4

def calculate_normalized_pdf():
    """Calculate the normalized PDF and its CDF for the target PDF."""
    total_probability = sum(target_pdf(zq) for zq in range(256))
    normalized_pdf = [target_pdf(zq) / total_probability for zq in range(256)]
    c = 1 / total_probability  # Calculate the value of c
    target_cdf_values = np.cumsum(normalized_pdf)  # CDF of target PDF
    return normalized_pdf, target_cdf_values, c

def calculate_original_histogram(original_image):
    """Calculate the original histogram, PDF, and CDF."""
    original_hist = cv2.calcHist([original_image], [0], None, [256], [0, 256]).flatten()
    original_pdf = original_hist / original_hist.sum()
    original_cdf = np.cumsum(original_pdf)  # CDF of original PDF
    return original_hist, original_pdf, original_cdf

def create_mapping_function(original_cdf, target_cdf_values):
    """Use interpolation to find the mapping function."""
    return np.interp(original_cdf, target_cdf_values, np.arange(256)).astype(np.uint8)

def apply_mapping(original_image, mapping_function):
    """Apply the mapping function to the original image."""
    matched_image = mapping_function[original_image]
    return cv2.equalizeHist(matched_image)

def plot_histogram(hist, title):
    """Plot histogram."""
    plt.figure(figsize=(12, 6))
    plt.title(title)
    plt.xlabel("Pixel Value")
    plt.ylabel("Pixel Count")
    plt.bar(np.arange(256), hist, width=1.0, color="b")
    plt.xlim([0, 256])
    plt.grid()
    plt.show()

def plot_images(original_image, matched_image):
    """Plot original and matched images side by side."""
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(original_image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Matched Image")
    plt.imshow(matched_image, cmap='gray')
    plt.axis('off')
    plt.show()

def plot_target_pdf(target_cdf_values):
    """Plot the target PDF (CDF)."""
    plt.figure(figsize=(12, 6))
    plt.title("Target PDF")
    plt.xlabel("Pixel Value")
    plt.ylabel("Probability")
    plt.plot(target_cdf_values)
    plt.xlim([0, 256])
    plt.show()

# Main execution flow
original_image = load_image('aerial_view.tif')
normalized_pdf, target_cdf_values, c = calculate_normalized_pdf()
original_hist, original_pdf, original_cdf = calculate_original_histogram(original_image)
mapping_function = create_mapping_function(original_cdf, target_cdf_values)
matched_image = apply_mapping(original_image, mapping_function)

print("c:", c)

# Save the matched image
cv2.imwrite("matched_image.png", matched_image)

# Plot original and matched images
plot_images(original_image, matched_image)

# Plot matched image histogram
matched_hist = cv2.calcHist([matched_image], [0], None, [256], [0, 256]).flatten()
plot_histogram(matched_hist, "Matched Image Histogram")

# Plot target PDF
plot_target_pdf(target_cdf_values)
