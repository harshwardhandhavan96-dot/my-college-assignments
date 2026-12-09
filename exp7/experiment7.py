"""Experiment 7: Sparse Lucas-Kanade optical flow. Press q to quit."""
import os
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(BASE, "input.mp4")   # use 0 for a webcam
cap = cv2.VideoCapture(SOURCE)
ok, old_frame = cap.read()
if not ok:
    cap.release()
    raise FileNotFoundError("Could not read input.mp4 or open webcam.")

old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
points_old = cv2.goodFeaturesToTrack(old_gray, **feature_params)
mask = np.zeros_like(old_frame)

lk_params = dict(
    winSize=(15, 15), maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if points_old is not None and len(points_old) > 0:
        points_new, status, error = cv2.calcOpticalFlowPyrLK(
            old_gray, frame_gray, points_old, None, **lk_params
        )
        if points_new is not None:
            good_new = points_new[status.flatten() == 1]
            good_old = points_old[status.flatten() == 1]

            for new, old in zip(good_new, good_old):
                x1, y1 = new.ravel().astype(int)
                x0, y0 = old.ravel().astype(int)
                cv2.line(mask, (x1, y1), (x0, y0), (0, 255, 0), 2)
                cv2.circle(frame, (x1, y1), 4, (0, 0, 255), -1)

            output = cv2.add(frame, mask)
            points_old = good_new.reshape(-1, 1, 2)
        else:
            output = frame
            points_old = None
    else:
        # Lost all points: re-detect and clear old trails
        output = frame
        mask = np.zeros_like(frame)
        points_old = cv2.goodFeaturesToTrack(frame_gray, **feature_params)

    cv2.imshow("Sparse Optical Flow", output)
    old_gray = frame_gray.copy()
    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
