import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Create folder to save images
os.makedirs("images", exist_ok=True)

# 1. Create a simple 100x100 black image with a white square in the middle
original_img = np.zeros((100, 100), dtype=np.uint8)
original_img[25:75, 25:75] = 255
cv2.imwrite("images/original.png", original_img)

# 2. Add random Gaussian noise
np.random.seed(1)
noise = np.random.normal(0, 25, (100, 100))
noisy_img = np.clip(original_img + noise, 0, 255).astype(np.uint8)
cv2.imwrite("images/noisy.png", noisy_img)

# 3. Apply the three spatial filters
mean_img = cv2.blur(noisy_img, (5, 5))
median_img = cv2.medianBlur(noisy_img, 5)
gaussian_img = cv2.GaussianBlur(noisy_img, (5, 5), 0)

cv2.imwrite("images/mean_filter.png", mean_img)
cv2.imwrite("images/median_filter.png", median_img)
cv2.imwrite("images/gaussian_filter.png", gaussian_img)

# 4. Show all 5 images side by side
plt.figure(figsize=(12, 3))

plt.subplot(1, 5, 1)
plt.imshow(original_img, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 5, 2)
plt.imshow(noisy_img, cmap="gray")
plt.title("Noisy")
plt.axis("off")

plt.subplot(1, 5, 3)
plt.imshow(mean_img, cmap="gray")
plt.title("Mean")
plt.axis("off")

plt.subplot(1, 5, 4)
plt.imshow(median_img, cmap="gray")
plt.title("Median")
plt.axis("off")

plt.subplot(1, 5, 5)
plt.imshow(gaussian_img, cmap="gray")
plt.title("Gaussian")
plt.axis("off")

plt.tight_layout()
plt.savefig("images/all_results.png")
plt.show()
