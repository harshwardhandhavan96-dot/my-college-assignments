# Experiment 4: Object detection with YOLO

**Files:** experiment4.py, input.jpg (street scene with a bus and people), input2.jpg (two people)
**Install:** `python -m pip install ultralytics`  (this also installs PyTorch; needs internet; ~1 GB)

## Steps
1. Make sure you are online. The first run downloads `yolov8n.pt` (~6 MB) automatically.
2. Open the `exp4` folder, then `experiment4.py`.
3. Run: `python experiment4.py`
4. Terminal lists each object, confidence and box, e.g. `bus conf=0.87`, `person conf=0.8x`.
5. A window shows the annotated image. Screenshot the window AND the terminal.
6. Change `input.jpg` to `input2.jpg` in the code (image_path) and run again.
7. Change `conf=0.25` to `0.5`; note which detections disappear.

## Observation to write
YOLO detects several objects in one pass, each with a box, class name and confidence.
A higher confidence threshold gives fewer but more certain detections.
