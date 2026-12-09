# Experiment 6: Facial expression recognition

**Files:** experiment6.py (live webcam, as in the manual), experiment6_image.py (photo version, no webcam needed)
**Install:** `python -m pip install opencv-python deepface tf-keras`  (use Python 3.10-3.12)
**Data:** your own face via webcam (or your own photo saved as `my_photo.jpg`). No sample photo is
included, because the manual requires consent to analyse anyone's face, so use yourself or a willing friend.

## A. Webcam version
1. Close Zoom/Teams/Camera apps (they lock the webcam).
2. Open the `exp6` folder, then `experiment6.py`. Run: `python experiment6.py`
3. First run is slow (models download). Wait for the window.
4. Make expressions: smile, frown, surprised face, neutral. Screenshot 2-3 different labels.
5. Press `q` to quit.

## B. Photo version (no webcam / laptop camera not working)
1. Save a clear, front-facing, well-lit selfie as `my_photo.jpg` in `exp6`.
2. Run: `python experiment6_image.py`
3. Terminal prints the dominant emotion and the % score for all 7 emotions; window shows the box + label.

## Troubleshooting
- Error mentioning keras: `python -m pip install tf-keras`
- Black window / can't open: another app uses the camera; try `VideoCapture(1)`.
- "Face not analyzed": improve lighting and face the camera.

## Observation to write
The label is only an estimate. Lighting, pose and model bias affect it, so it is not proof of
real emotion.
