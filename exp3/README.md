# Experiment 3: SIFT keypoints and descriptors

**Files:** experiment3.py, input.jpg (a textured building photo, which gives many keypoints)
**Install:** opencv-python numpy matplotlib (OpenCV 4.4 or newer includes SIFT)

## Steps
1. Open the `exp3` folder, then `experiment3.py`.
2. Run: `python experiment3.py`
3. Terminal shows e.g. `Number of SIFT keypoints: 4566` and `Descriptor shape: (4566, 128)`.
4. The window shows circles on the image: circle size = scale, line = orientation.
   Screenshot the window and the terminal.
5. Try a flat image (blue sky / plain wall) and compare: far fewer keypoints.

## If `cv2.SIFT_create` is missing
`python -m pip install --upgrade opencv-python`

## Observation to write
Keypoints cluster on corners and textured regions; each has a 128-number descriptor
that is robust to scale and rotation.
