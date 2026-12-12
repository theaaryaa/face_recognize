# Real-Time AI Face Detection, 12-Emotion & Face Identification System

A modular desktop computer vision application built with Python, OpenCV, Ultralytics YOLO / OpenCV YuNet / MediaPipe, CustomTkinter, and SQLite. It detects and tracks multiple human faces in real time, classifies **12 facial emotions** with resting-neutral calibration, and identifies people locally from your named reference photos in `known_faces/`.

## Project Structure

```text
RealTimeAIFaceDetection/
├── main.py
├── detector.py
├── emotion.py
├── recognizer.py
├── camera.py
├── database.py
├── config.py
├── requirements.txt
├── README.md
├── known_faces/
├── models/
├── detected_faces/
├── screenshots/
└── assets/
```

## Installation

```bash
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Model Setup & Named Face Enrollment

1. **YOLO Face Weights (Recommended)**: Place a pretrained YOLOv8 face detection checkpoint at `models/yolov8n-face.pt`.
2. **OpenCV YuNet ONNX (Automatic Zero-Config Fallback)**: If `yolov8n-face.pt` is absent, the app automatically downloads OpenCV's official `face_detection_yunet_2023mar.onnx` into `models/`.
3. **12-Emotion Detector (`emotion.py`)**: Automatically downloads MediaPipe's pretrained `face_landmarker.task` (52 blendshapes) into `models/` to classify **Happy, Excited, Surprised, Angry, Sad, Fearful, Disgusted, Contempt, Confused, Playful, Sleepy, and Neutral**. Click **Calibrate Neutral** while relaxed to adapt to your personal resting face.
4. **Named Face Identification (`recognizer.py` + `known_faces/`)**:
   - Click **Add Known Face** in the GUI to select a clear photo and enter the person's name, OR
   - Place reference photos directly in `known_faces/Alice.jpg` or `known_faces/Alice/photo1.jpg`.
   - `recognizer.py` automatically downloads OpenCV's official `face_recognition_sface_2021dec.onnx` into `models/` (and falls back cleanly to a 128-D local descriptor offline). Identified faces are highlighted with sky-blue bounding boxes and logged to SQLite & CSV.

## Running the Application

```bash
python main.py
```

## Troubleshooting

- **Camera fails to open**: Close Zoom/Teams/browser tabs using the webcam, grant OS camera permissions, and click **Refresh Cameras**.
- **Low FPS on CPU**: Lower **Inference Resolution Scale** to `50% (Max FPS)` or choose `OpenCV YuNet (ONNX)`.
- **Missing Tkinter on Linux**: Run `sudo apt-get install python3-tk`.
