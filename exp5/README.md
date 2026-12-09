# Experiment 5: Faster R-CNN object detection

**Files:** experiment5.py, input.jpg (bus scene), input2.jpg (two people)
**Install:** torch + torchvision from https://pytorch.org/get-started/locally/ (choose Pip + CPU),
then `python -m pip install pillow matplotlib`

## Steps
1. Install PyTorch using the command from the pytorch.org selector.
2. Be online for the first run; it downloads ~160 MB of pretrained weights (cached afterwards).
3. Open the `exp5` folder, then `experiment5.py`.
4. Run: `python experiment5.py` (takes a few seconds to ~1 minute on CPU).
5. Terminal prints each detection with score (only those >= 0.60).
6. A window shows red boxes + labels. Screenshot the window AND the terminal.
7. Use the SAME image (input.jpg) as Experiment 4 and compare YOLO vs Faster R-CNN
   (speed, number of detections, confidence).
8. Change `threshold = 0.60` to 0.9 and note what changes.

## Observation to write
Faster R-CNN is two-stage (Region Proposal Network, then classification): generally
accurate but slower than single-stage YOLO.
