# Experiment 2: Histogram of Oriented Gradients (HOG)

**Files:** experiment2.py, input.jpg (a standing pedestrian, the case HOG was designed for)
**Install:** opencv-python numpy matplotlib scikit-image (scikit-image only for the HOG picture)

## Steps
1. Open the `exp2` folder, then `experiment2.py`.
2. Run: `python experiment2.py`
3. Read the terminal output; it should show:
       HOG feature vector shape: (3780,)
       Number of HOG features: 3780
4. A window shows the resized image next to the HOG visualisation (edge directions).
   Screenshot the window AND the terminal.
5. Try another photo as `input.jpg`: the count stays 3780 because every image is resized to 64x128.

## Why 3780?
(64-16)/8+1 = 7 blocks across; (128-16)/8+1 = 15 blocks down; 7*15 = 105 blocks;
each block = 4 cells x 9 bins = 36 values; 105 * 36 = 3780.

## Observation to write
HOG captures edge/gradient direction; the person's outline shows up as strong oriented strokes.
