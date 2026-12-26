import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
from mediapipe.tasks.python.vision import pose_landmarker as mp_pose
from pathlib import Path

POSE_CONNECTIONS = mp_pose.PoseLandmarksConnections.POSE_LANDMARKS

model_path = Path(__file__).resolve().with_name("pose_landmarker.task")

if not model_path.is_file():
    print(f"Missing pose_landmarker.task model file: {model_path}")
    raise SystemExit(1)

base_options = python.BaseOptions(model_asset_path=str(model_path))
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
)

cap = cv2.VideoCapture(0)
try:
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_timestamp_ms = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 1

            if results.pose_landmarks:
                for pose_landmarks in results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        pose_landmarks,
                        POSE_CONNECTIONS,
                    )

            cv2.imshow("Measure Me - Pose", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
    