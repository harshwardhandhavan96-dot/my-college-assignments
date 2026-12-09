"""Experiment 2: Histogram of Oriented Gradients (HOG)."""
import os
import cv2
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
img = cv2.imread(os.path.join(BASE, "input.jpg"))
if img is None:
    raise FileNotFoundError("Place input.jpg in the program folder.")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, (64, 128))          # (width, height)

hog = cv2.HOGDescriptor(
    _winSize=(64, 128),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)
features = hog.compute(gray)

print("HOG feature vector shape:", features.shape)
print("Number of HOG features:", features.size)
# 7 blocks across x 15 blocks down x 4 cells/block x 9 bins = 3780

# Optional: visualise HOG with scikit-image (pip install scikit-image)
try:
    from skimage.feature import hog as sk_hog
    from skimage import exposure
    _, hog_image = sk_hog(gray, orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), visualize=True)
    hog_image = exposure.rescale_intensity(hog_image, in_range=(0, hog_image.max() or 1))
    fig, ax = plt.subplots(1, 2, figsize=(8, 6))
    ax[0].imshow(gray, cmap="gray"); ax[0].set_title("Image used for HOG extraction")
    ax[1].imshow(hog_image, cmap="gray"); ax[1].set_title("HOG visualisation")
    for a in ax: a.axis("off")
except ImportError:
    plt.imshow(gray, cmap="gray")
    plt.title("Image used for HOG extraction")
    plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(BASE, "output_exp2.png"), dpi=150)
plt.show()
