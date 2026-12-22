# Measure Me 📏

**Hardware-free anthropometric body measurement from standard 2D images using computer vision.**

`Measure_me` is a lightweight Python tool built with OpenCV and MediaPipe Pose that extracts real-world tailoring and garment measurements from standard photos—eliminating the need for expensive 3D LiDAR scanners or proprietary APIs.

---

## 🎯 Why Measure Me?

While enterprise fashion brands rely on costly 3D body-scanning hardware, independent tailors, bespoke garment makers, and small fashion-tech developers lack accessible, open-source tools to capture accurate body dimensions remotely. 

`Measure_me` bridges this gap by translating 2D pose landmarks and reference scaling into practical tailoring metrics on standard consumer devices.

---

## ✨ Key Features

* **Zero Specialized Hardware:** Works with standard RGB images captured on everyday smartphones or webcams.
* **Pose Landmark Detection:** Uses MediaPipe Pose (`mp_pose`) to identify key anatomical joints and body contours.
* **Pixel-to-Real-World Calibration:** Converts pixel distances into real-world units (cm/inches) using reference object scaling or known subject height.
* **Tailor-Ready Outputs:** Extracts core garment dimensions (e.g., shoulder width, chest/bust, waist, hip, sleeve length, and inseam).

---

## 🛠️ Tech Stack

* **Language:** Python 3.9+
* **Computer Vision:** OpenCV (`opencv-python`)
* **Pose Estimation:** MediaPipe (`mediapipe`)
* **Numerical Processing:** NumPy

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/Olaitan34/Measure_me.git](https://github.com/Olaitan34/Measure_me.git)
cd Measure_me