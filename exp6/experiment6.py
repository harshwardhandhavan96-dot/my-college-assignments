"""Experiment 6: Live facial expression recognition (OpenCV + DeepFace). Press q to quit."""
import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0)               # try 1 if 0 does not work
if not cap.isOpened():
    raise RuntimeError("Webcam could not be opened.")

frame_count = 0
label = "Analyzing..."
region = None

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame_count += 1
    # Analyse every 10th frame to keep the video smooth
    if frame_count % 10 == 0:
        try:
            analysis = DeepFace.analyze(
                frame, actions=["emotion"],
                enforce_detection=False, silent=True,
            )
            if isinstance(analysis, list):
                analysis = analysis[0]
            label = analysis.get("dominant_emotion", "Unknown")
            region = analysis.get("region")
        except Exception:
            label = "Face not analyzed"
            region = None

    # Draw a box only when a real face region (not the whole frame) was found
    if region and region["w"] < frame.shape[1] * 0.95:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.putText(frame, f"Expression: {label}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Facial Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
