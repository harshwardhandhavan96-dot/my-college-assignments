"""Experiment 1: Grey-level transformations (negative, log, gamma)."""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
img = cv2.imread(os.path.join(BASE, "input.jpg"), cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Place input.jpg in the program folder.")

# 1. Image negative: s = 255 - r
negative = 255 - img

# 2. Log transformation: s = c * log(1 + r), scaled back to 0-255
log_img = np.log1p(img.astype(np.float32))
log_img = cv2.normalize(log_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# 3. Gamma (power-law) transformation: s = 255 * (r/255)^gamma
def gamma_transform(image, gamma):
    return np.array(255 * (image / 255.0) ** gamma, dtype=np.uint8)

gamma_img = gamma_transform(img, 0.6)       # gamma < 1 brightens
gamma_dark = gamma_transform(img, 1.8)      # gamma > 1 darkens (extra, for comparison)

images = [
    ("Original", img),
    ("Negative", negative),
    ("Log Transformation", log_img),
    ("Gamma = 0.6 (brighter)", gamma_img),
    ("Gamma = 1.8 (darker)", gamma_dark),
]

plt.figure(figsize=(12, 7))
for i, (title, image) in enumerate(images, 1):
    plt.subplot(2, 3, i)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "output_exp1.png"), dpi=150)
plt.show()

for title, image in images:
    print(f"{title:28s} mean intensity = {image.mean():.1f}")
