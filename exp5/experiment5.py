"""Experiment 5: Faster R-CNN (R-CNN family) with pretrained Torchvision weights.
Labels (class name + confidence) are drawn ABOVE each bounding box."""
import os
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)

BASE = os.path.dirname(os.path.abspath(__file__))
image = Image.open(os.path.join(BASE, "input.jpg")).convert("RGB")   # try input2.jpg too


def load_font(size):
    """Try common fonts on Windows / Mac / Linux, else fall back to default."""
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)    # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def draw_detection(draw, box, text, font, color="red", width=4):
    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    # measure the label and draw it on a filled background ABOVE the box
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    pad = 4
    top = y1 - th - 2 * pad
    if top < 0:                       # no room above -> put it just inside the box
        top = y1
    draw.rectangle((x1, top, x1 + tw + 2 * pad, top + th + 2 * pad), fill=color)
    draw.text((x1 + pad - l, top + pad - t), text, fill="white", font=font)


weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT   # downloads ~160 MB first time
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()
categories = weights.meta["categories"]

with torch.no_grad():
    prediction = model([to_tensor(image)])[0]

draw = ImageDraw.Draw(image)
font = load_font(max(18, image.width // 35))        # font scales with image size
line_width = max(3, image.width // 250)
threshold = 0.60
kept = 0
for box, label, score in zip(
        prediction["boxes"], prediction["labels"], prediction["scores"]):
    if float(score) >= threshold:
        coords = [int(v) for v in box.tolist()]
        name = categories[int(label)]
        draw_detection(draw, coords, f"{name} {float(score):.2f}", font,
                       color="red", width=line_width)
        print(name, round(float(score), 3))
        kept += 1
print("Detections above threshold:", kept)

plt.figure(figsize=(9, 7))
plt.imshow(image)
plt.title("Faster R-CNN Object Detection")
plt.axis("off")
plt.savefig(os.path.join(BASE, "output_exp5.png"), dpi=150, bbox_inches="tight")
plt.show()
