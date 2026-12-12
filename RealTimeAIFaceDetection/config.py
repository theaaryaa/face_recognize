"""Central configuration for the Real-Time AI Face Detection System."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
DETECTED_FACES_DIR = BASE_DIR / "detected_faces"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = BASE_DIR / "detection_history.db"

# Pretrained face detection, 12-emotion blendshape, and local face identification models
YOLO_FACE_MODEL_PATH = MODELS_DIR / "yolov8n-face.pt"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
FACE_LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

# Model choices exposed in the GUI
MODEL_YOLO = "YOLO Face (Ultralytics)"
MODEL_YUNET = "OpenCV YuNet (ONNX)"
MODEL_MEDIAPIPE = "MediaPipe BlazeFace"
AVAILABLE_MODELS = [MODEL_YOLO, MODEL_YUNET, MODEL_MEDIAPIPE]

# Camera defaults
DEFAULT_CAMERA_INDEX = 0
DEFAULT_FRAME_WIDTH = 1280
DEFAULT_FRAME_HEIGHT = 720
MAX_CAMERA_PROBE_INDEX = 5
MAX_CONSECUTIVE_READ_FAILURES = 25

# Detection, tracking & face identification defaults
DEFAULT_CONFIDENCE = 0.50
DEFAULT_NMS_THRESHOLD = 0.35
DEFAULT_SCALE_FACTOR = 0.75
TRACKER_IOU_THRESHOLD = 0.30
TRACKER_MAX_MISSED_FRAMES = 12
DEFAULT_ENABLE_RECOGNITION = True
DEFAULT_SFACE_THRESHOLD = 0.363
DEFAULT_FALLBACK_ID_THRESHOLD = 0.62

# Automatic SQLite logging interval (seconds) while faces are detected
AUTO_LOG_INTERVAL_SECONDS = 5.0

# GUI refresh rate (milliseconds)
GUI_UPDATE_INTERVAL_MS = 20

# Dark Navy Dashboard Palette
THEME = {
    "bg_root": "#070D19",
    "bg_card": "#0E1729",
    "bg_card_alt": "#131F36",
    "bg_input": "#16233D",
    "border": "#1E2D4A",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent_blue": "#2563EB",
    "accent_blue_hover": "#1D4ED8",
    "accent_green": "#22C55E",
    "accent_green_dark": "#15803D",
    "accent_sky": "#38BDF8",
    "accent_amber": "#F59E0B",
    "accent_red": "#DC2626",
    "accent_red_hover": "#B91C1C",
}

# BGR colors for OpenCV drawing
BBOX_COLOR_BGR = (94, 197, 34)        # #22C55E green for unnamed faces
BBOX_IDENTIFIED_BGR = (248, 189, 56)  # #38BDF8 sky-blue for identified people
BBOX_TEXT_BG_BGR = (25, 13, 7)        # Dark navy label chip
BBOX_TEXT_COLOR_BGR = (249, 245, 241) # Light text
KEYPOINT_COLOR_BGR = (235, 99, 37)    # Subtle blue accent for landmarks


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (
        MODELS_DIR,
        KNOWN_FACES_DIR,
        DETECTED_FACES_DIR,
        SCREENSHOTS_DIR,
        ASSETS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
