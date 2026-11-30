# Real-Time AI Face Detection System Using Webcam

A modular desktop computer vision application built with Python, OpenCV, Ultralytics YOLO / OpenCV YuNet / MediaPipe, CustomTkinter, and SQLite. It detects and tracks multiple human faces in real time without performing identity recognition.

## Project Structure

```text
RealTimeAIFaceDetection/
├── main.py
├── detector.py
├── camera.py
├── database.py
├── config.py
├── requirements.txt
├── README.md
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

## Model Setup (Detection Only — No Face Recognition)

1. **YOLO Face Weights (Recommended)**: Place a pretrained YOLOv8 face detection checkpoint at `models/yolov8n-face.pt`.
2. **OpenCV YuNet ONNX (Automatic Zero-Config Fallback)**: If `yolov8n-face.pt` is absent, the app automatically downloads OpenCV's official `face_detection_yunet_2023mar.onnx` into `models/`.
3. **MediaPipe BlazeFace**: Selectable anytime from the GUI Model dropdown.

## Running the Application

```bash
python main.py
```

## Troubleshooting

- **Camera fails to open**: Close Zoom/Teams/browser tabs using the webcam, grant OS camera permissions, and click **Refresh Cameras**.
- **Low FPS on CPU**: Lower **Inference Resolution Scale** to `50% (Max FPS)` or choose `OpenCV YuNet (ONNX)`.
- **Missing Tkinter on Linux**: Run `sudo apt-get install python3-tk`.
