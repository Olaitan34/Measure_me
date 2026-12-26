import argparse
import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
from mediapipe.tasks.python.vision import pose_landmarker as mp_pose

import measurements

POSE_CONNECTIONS = mp_pose.PoseLandmarksConnections.POSE_LANDMARKS
MIN_VISIBILITY = 0.5

styles_path = Path(__file__).resolve().with_name("styles.json")
with styles_path.open(encoding="utf-8") as styles_file:
    styles = json.load(styles_file)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--height-cm",
    type=float,
    default=175.0,
    help="Assumed subject height in centimeters (default: 175.0)",
)
parser.add_argument(
    "--cm-per-pixel",
    type=float,
    help="Use a fixed centimeters-per-pixel scale instead of pose calibration",
)
parser.add_argument(
    "--style",
    choices=styles,
    default="full_set",
    help="Measurement preset to use (default: full_set)",
)
args = parser.parse_args()
if args.cm_per_pixel is not None and (
    not math.isfinite(args.cm_per_pixel) or args.cm_per_pixel <= 0
):
    parser.error("--cm-per-pixel must be a finite value greater than zero")
style_config = styles[args.style]
required_measurements = set(style_config["required_measurements"])
ease_cm = style_config["ease_cm"]


def compute_cm_per_pixel(landmarks, frame_height, height_cm, min_visibility=0.5):
    nose = landmarks[0]
    if nose.visibility is None or nose.visibility < min_visibility:
        return None

    visible_feet = [
        landmarks[index]
        for index in (27, 28, 29, 30)
        if landmarks[index].visibility is not None
        and landmarks[index].visibility >= min_visibility
    ]
    if not visible_feet:
        return None

    lowest_foot = max(visible_feet, key=lambda landmark: landmark.y)
    pixel_height = (lowest_foot.y - nose.y) * frame_height
    if pixel_height <= 0:
        return None

    return height_cm / pixel_height


def landmarks_are_visible(landmarks, indices, min_visibility=MIN_VISIBILITY):
    return all(
        landmarks[index].visibility is not None
        and landmarks[index].visibility >= min_visibility
        for index in indices
    )


def save_capture(
    frame,
    measurement_buffer,
    height_cm,
    cm_per_pixel,
    style,
    ease_cm,
):
    values_by_measurement = {}
    for measurement_values in measurement_buffer:
        for name, value in measurement_values.items():
            values_by_measurement.setdefault(name, []).append(value)
    averaged_measurements = {
        name: sum(values) / len(values)
        for name, values in values_by_measurement.items()
    }

    captured_at = datetime.now().astimezone()
    timestamp = captured_at.strftime("%Y%m%d_%H%M%S_%f")
    captures_dir = Path(__file__).resolve().parent / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)

    json_path = captures_dir / f"capture_{timestamp}.json"
    image_path = captures_dir / f"capture_{timestamp}.png"
    if not cv2.imwrite(str(image_path), frame):
        raise OSError(f"Could not save annotated frame: {image_path}")

    capture_data = {
        "captured_at": captured_at.isoformat(),
        "height_cm": height_cm,
        "cm_per_pixel": cm_per_pixel,
        "style": style,
        "ease_cm": ease_cm,
        "measurements_cm": averaged_measurements,
    }
    with json_path.open("w", encoding="utf-8") as capture_file:
        json.dump(capture_data, capture_file, indent=2)

    print(f"Saved capture: {json_path}")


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
        last_print_time = None
        last_cm_per_pixel = None
        measurement_buffer = deque(maxlen=15)

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            active_scale = (
                args.cm_per_pixel
                if args.cm_per_pixel is not None
                else last_cm_per_pixel
            )
            measurement_overlay_lines = []
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 1

            if results.pose_landmarks:
                current_time = time.monotonic()
                should_log = (
                    last_print_time is None or current_time - last_print_time >= 1
                )
                for pose_landmarks in results.pose_landmarks:
                    if args.cm_per_pixel is None:
                        current_cm_per_pixel = compute_cm_per_pixel(
                            pose_landmarks,
                            frame.shape[0],
                            args.height_cm,
                            MIN_VISIBILITY,
                        )
                        if current_cm_per_pixel is not None:
                            last_cm_per_pixel = current_cm_per_pixel
                    active_scale = (
                        args.cm_per_pixel
                        if args.cm_per_pixel is not None
                        else last_cm_per_pixel
                    )

                    if should_log:
                        coordinates = ", ".join(
                            f"{name}: {(landmark.x, landmark.y, landmark.visibility)}"
                            for name, landmark in (
                                ("Left shoulder (11)", pose_landmarks[11]),
                                ("Right shoulder (12)", pose_landmarks[12]),
                                ("Left hip (23)", pose_landmarks[23]),
                                ("Right hip (24)", pose_landmarks[24]),
                            )
                        )
                        scale = (
                            f"cm_per_pixel: {active_scale}"
                            if active_scale is not None
                            else "Step back so full body is visible"
                        )
                        print(f"{coordinates}, {scale}")

                    mp_drawing.draw_landmarks(
                        frame,
                        pose_landmarks,
                        POSE_CONNECTIONS,
                    )

                    if active_scale is not None:
                        frame_height, frame_width = frame.shape[:2]
                        pixel_coordinates = {
                            index: (
                                pose_landmarks[index].x * frame_width,
                                pose_landmarks[index].y * frame_height,
                            )
                            for index in (11, 12, 13, 14, 15, 16, 23, 24, 25, 27)
                        }
                        measurement_values = {}
                        measurement_lines = []

                        if (
                            "shoulder_width" in required_measurements
                            and landmarks_are_visible(pose_landmarks, (11, 12))
                        ):
                            value = measurements.shoulder_width(
                                pixel_coordinates[11],
                                pixel_coordinates[12],
                                active_scale,
                            )
                            measurement_values["shoulder_width"] = value
                            measurement_lines.append(
                                f"Shoulder width: {value:.1f} cm"
                            )

                        if (
                            "left_sleeve_length" in required_measurements
                            and landmarks_are_visible(pose_landmarks, (11, 13, 15))
                        ):
                            value = measurements.left_sleeve_length(
                                pixel_coordinates[11],
                                pixel_coordinates[13],
                                pixel_coordinates[15],
                                active_scale,
                            )
                            measurement_values["left_sleeve_length"] = value
                            measurement_lines.append(f"Left sleeve: {value:.1f} cm")

                        if (
                            "right_sleeve_length" in required_measurements
                            and landmarks_are_visible(pose_landmarks, (12, 14, 16))
                        ):
                            value = measurements.right_sleeve_length(
                                pixel_coordinates[12],
                                pixel_coordinates[14],
                                pixel_coordinates[16],
                                active_scale,
                            )
                            measurement_values["right_sleeve_length"] = value
                            measurement_lines.append(f"Right sleeve: {value:.1f} cm")

                        if (
                            "torso_length" in required_measurements
                            and landmarks_are_visible(
                                pose_landmarks,
                                (11, 12, 23, 24),
                            )
                        ):
                            value = measurements.torso_length(
                                pixel_coordinates[11],
                                pixel_coordinates[12],
                                pixel_coordinates[23],
                                pixel_coordinates[24],
                                active_scale,
                            )
                            measurement_values["torso_length"] = value
                            measurement_lines.append(f"Torso length: {value:.1f} cm")

                        if (
                            "left_outseam" in required_measurements
                            and landmarks_are_visible(
                                pose_landmarks,
                                (23, 25, 27),
                            )
                        ):
                            value = measurements.left_outseam(
                                pixel_coordinates[23],
                                pixel_coordinates[25],
                                pixel_coordinates[27],
                                active_scale,
                            )
                            measurement_values["left_outseam"] = value
                            measurement_lines.append(f"Left outseam: {value:.1f} cm")

                        if measurement_values:
                            measurement_buffer.append(measurement_values)
                        measurement_overlay_lines.extend(measurement_lines)

                if should_log:
                    last_print_time = current_time

            # Keep inference anatomical; mirror only the annotated preview.
            display_frame = cv2.flip(frame, 1)
            for line_number, text in enumerate(measurement_overlay_lines):
                position = (10, 30 + line_number * 28)
                cv2.putText(
                    display_frame,
                    text,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display_frame,
                    text,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            scale_status = (
                "Scale: locked"
                if active_scale is not None
                else "Scale: missing — step back or pass --cm-per-pixel"
            )
            status_position = (10, max(22, display_frame.shape[0] - 15))
            cv2.putText(
                display_frame,
                scale_status,
                status_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                scale_status,
                status_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Measure Me - Pose", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                save_capture(
                    display_frame,
                    measurement_buffer,
                    args.height_cm,
                    active_scale,
                    args.style,
                    ease_cm,
                )
            elif key == ord("q"):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
    