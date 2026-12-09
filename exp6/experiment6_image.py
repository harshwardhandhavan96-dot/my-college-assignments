"""Experiment 6 (no-webcam version): facial expression recognition on a photo.

Put a clear, front-facing photo of YOURSELF (or someone who agreed) in this
folder as my_photo.jpg, then run:  python experiment6_image.py
Optional: python experiment6_image.py path/to/other_photo.jpg
"""
import os
import sys
import cv2
import matplotlib.pyplot as plt
from deepface import DeepFace

BASE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "my_photo.jpg")

img = cv2.imread(path)
if img is None:
    raise FileNotFoundError(f"Could not read {path}. Save your photo as my_photo.jpg here.")

try:
    faces = DeepFace.analyze(img, actions=["emotion"], enforce_detection=True, silent=True)
except ValueError:
    raise SystemExit("No face detected. Use a clearer, front-facing, well-lit photo.")

if isinstance(faces, dict):
    faces = [faces]

for i, face in enumerate(faces, 1):
    r = face["region"]
    label = face["dominant_emotion"]
    cv2.rectangle(img, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (255, 0, 0), 2)
    cv2.putText(img, label, (r["x"], max(20, r["y"] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    print(f"Face {i}: dominant emotion = {label}")
    for emo, score in sorted(face["emotion"].items(), key=lambda kv: -kv[1]):
        print(f"   {emo:9s} {score:6.2f} %")

plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Facial Expression Recognition")
plt.axis("off")
plt.savefig(os.path.join(BASE, "output_exp6.png"), dpi=150)
plt.show()
