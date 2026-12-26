# Measure Me

Measure Me is currently a webcam pose-detection demo. It uses OpenCV to read
from webcam index `0` and MediaPipe Pose Landmarker to detect and draw pose
landmarks.

## Setup

From the repository directory, create and activate a virtual environment, then
install the required packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install opencv-python mediapipe
```

Place a compatible `pose_landmarker.task` model file beside `main.py`. The
program reports an error and exits if this file is missing. Then start the
demo:

```powershell
python main.py
```

## Controls

Press `q` in the **Measure Me - Pose** window to exit. The webcam and OpenCV
windows are released when the program exits.

## Current status

The program displays the webcam feed with detected pose landmarks and
connections. It does not calculate body measurements. Body-measurement math
is a future milestone.
