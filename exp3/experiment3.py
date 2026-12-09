"""Experiment 3: SIFT keypoints and descriptors."""
import os
import cv2
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
img = cv2.imread(os.path.join(BASE, "input.jpg"))
if img is None:
    raise FileNotFoundError("Place input.jpg in the program folder.")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)

result = cv2.drawKeypoints(
    img, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

print("Number of SIFT keypoints:", len(keypoints))
print("Descriptor shape:", None if descriptors is None else descriptors.shape)

plt.figure(figsize=(9, 7))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title(f"SIFT Keypoints ({len(keypoints)})")
plt.axis("off")
plt.savefig(os.path.join(BASE, "output_exp3.png"), dpi=150)
plt.show()
