"""Experiment 4: Object detection with a pretrained YOLO model (Ultralytics)."""
import os
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(BASE, "input.jpg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("Place input.jpg in the program folder.")

model = YOLO("yolov8n.pt")          # pretrained nano model (downloads on first run)
results = model.predict(source=image_path, conf=0.25, verbose=False)

count = 0
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        print(f"{model.names[class_id]:15s} conf={confidence:.3f}  box=({x1},{y1},{x2},{y2})")
        count += 1
print("Total objects detected:", count)

annotated = results[0].plot()       # BGR image with boxes + labels
plt.figure(figsize=(9, 7))
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
plt.title("YOLO Object Detection")
plt.axis("off")
plt.savefig(os.path.join(BASE, "output_exp4.png"), dpi=150)
plt.show()
