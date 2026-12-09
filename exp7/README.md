# Experiment 7: Optical flow (Lucas-Kanade)

**Files:** experiment7.py, input.mp4 (pedestrians walking, 768x576, ~80 s)
**Install:** opencv-python numpy

## Steps
1. Open the `exp7` folder, then `experiment7.py`.
2. Run: `python experiment7.py`
3. A video window opens: red dots = tracked points, green lines = their motion paths.
4. Take 2-3 screenshots at different moments (e.g. early, middle).
5. Press `q` to quit (the program also stops when the video ends).
6. Webcam version: change `SOURCE = os.path.join(BASE, "input.mp4")` to `SOURCE = 0`,
   then move your hand/head in front of the camera.
7. Experiment: change `maxCorners=100` to 300 and `qualityLevel=0.3` to 0.1; note the effect.

## Note
Points are detected on the first frame. If a walker leaves the scene its points are lost;
the script automatically re-detects points when all are lost.

## Observation to write
Sparse optical flow follows feature points between frames; trails show direction and size
of motion. It fails with fast motion, blur, lighting changes and occlusion.
