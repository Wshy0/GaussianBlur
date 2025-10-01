import numpy as np
import PIL.Image as Image

def manual_gaussian_kernel(size=3, sigma=1):
    assert size % 2 == 1, "Size must be odd"
    kernel = np.zeros((size, size), dtype=np.float32)
    offset = size // 2
    total = 0.0

    for x in range(-offset, offset + 1):
        for y in range(-offset, offset + 1):
            value = (1 / (2 * np.pi * sigma**2)) * np.exp(-(x**2 + y**2) / (2 * sigma**2))
            kernel[x + offset, y + offset] = value
            total += value

    kernel /= total
    return kernel

# Load and convert image to grayscale
image = Image.open("photos/image.png").convert("L")  # Convert to grayscale
image_array = np.array(image, dtype=np.float32)

# Create kernel and pad image
#Recommended kernel sizes by sigma: 3, 7, 13, 19 / 1, 1.5, 2, 3
kernel = manual_gaussian_kernel(size=19, sigma=3)
pad = kernel.shape[0] // 2
padded_img = np.pad(image_array, pad_width=pad, mode='edge')

# Prepare output array
output = np.zeros_like(image_array)

# Apply convolution
for i in range(image_array.shape[0]):
    for j in range(image_array.shape[1]):
        region = padded_img[i:i + kernel.shape[0], j:j + kernel.shape[1]]
        output[i, j] = np.sum(region * kernel)

# Save output image
blurred_image = Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))
blurred_image.save("photos/image_blurred.png")