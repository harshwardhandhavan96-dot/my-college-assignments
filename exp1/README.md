# Experiment 1: Grey-level transformations

**Files:** experiment1.py, input.jpg (a low-contrast grayscale moon photo, ideal for seeing the effect)
**Install:** opencv-python numpy matplotlib

## Steps
1. Open the `exp1` folder in VS Code (or `cd exp1` in the terminal).
2. Open `experiment1.py` and read the three transforms: negative, log, gamma.
3. Run: `python experiment1.py`
4. A window with 5 images opens. Screenshot it. Close it to finish.
5. Copy the terminal output (mean intensity of each image) into your record.
6. Try your own image: replace `input.jpg` with any photo (same name) and re-run.
7. Experiment: change `0.6` / `1.8` in the code to other gamma values and note the effect.

## Expected output
Original, Negative (inverted), Log (much brighter), Gamma 0.6 (brighter), Gamma 1.8 (darker).
Mean intensities (this sample): original ~112, negative ~143, log ~216, gamma0.6 ~155, gamma1.8 ~58.

## Observation to write
Log and gamma<1 stretch dark values and reveal detail in dark regions; gamma>1 darkens;
negative reverses brightness. Best choice depends on the image.
