import JSZip from 'jszip';

export interface PythonProjectFile {
  path: string;
  name: string;
  language: 'python' | 'markdown' | 'text';
  summary: string;
  content: string;
}

export const PYTHON_PROJECT_DIRECTORIES = [
  'models',
  'detected_faces',
  'screenshots',
  'assets',
];

export const PYTHON_PROJECT_FILES: PythonProjectFile[] = [
  {
    path: 'config.py',
    name: 'config.py',
    language: 'python',
    summary: 'Central paths, dark-navy theme palette, model URLs, and default detector/camera settings.',
    content: `"""Central configuration for the Real-Time AI Face Detection System."""

from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DETECTED_FACES_DIR = BASE_DIR / "detected_faces"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = BASE_DIR / "detection_history.db"

# Pretrained face detection model files (detection only, no identity recognition)
YOLO_FACE_MODEL_PATH = MODELS_DIR / "yolov8n-face.pt"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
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

# Detection & tracking defaults
DEFAULT_CONFIDENCE = 0.50
DEFAULT_NMS_THRESHOLD = 0.35
DEFAULT_SCALE_FACTOR = 0.75
TRACKER_IOU_THRESHOLD = 0.30
TRACKER_MAX_MISSED_FRAMES = 12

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
    "accent_amber": "#F59E0B",
    "accent_red": "#DC2626",
    "accent_red_hover": "#B91C1C",
}

# BGR colors for OpenCV drawing
BBOX_COLOR_BGR = (94, 197, 34)        # #22C55E green
BBOX_TEXT_BG_BGR = (25, 13, 7)        # Dark navy label chip
BBOX_TEXT_COLOR_BGR = (249, 245, 241) # Light text
KEYPOINT_COLOR_BGR = (235, 99, 37)    # Subtle blue accent for landmarks


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (MODELS_DIR, DETECTED_FACES_DIR, SCREENSHOTS_DIR, ASSETS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
`,
  },
  {
    path: 'camera.py',
    name: 'camera.py',
    language: 'python',
    summary: 'Threaded OpenCV webcam capture manager with OS backend detection, device probing, and disconnect recovery.',
    content: `"""Thread-safe webcam capture manager with device discovery and error handling."""

from __future__ import annotations

import platform
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_FRAME_HEIGHT,
    DEFAULT_FRAME_WIDTH,
    MAX_CAMERA_PROBE_INDEX,
    MAX_CONSECUTIVE_READ_FAILURES,
)


class CameraError(RuntimeError):
    """Raised when a webcam cannot be opened, configured, or read."""


def _open_capture(camera_index: int) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture using the most reliable OS backend."""
    system = platform.system()
    if system == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
        return cap
    if system == "Darwin":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
        return cap
    return cv2.VideoCapture(camera_index)


def list_available_cameras(max_index: int = MAX_CAMERA_PROBE_INDEX) -> List[int]:
    """Probe camera indices and return a list of working device indices."""
    available: List[int] = []
    for index in range(max_index):
        cap = _open_capture(index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                available.append(index)
        cap.release()
    return available


class CameraManager:
    """Captures frames continuously in a background thread to keep the GUI responsive."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = DEFAULT_FRAME_WIDTH,
        height: int = DEFAULT_FRAME_HEIGHT,
        mirror: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._capture_fps: float = 0.0
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def capture_fps(self) -> float:
        with self._lock:
            return self._capture_fps

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def start(self, camera_index: Optional[int] = None) -> None:
        """Open the webcam and start the background capture loop."""
        if self._running:
            self.stop()

        if camera_index is not None:
            self.camera_index = camera_index

        cap = _open_capture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Unable to open Camera #{self.camera_index}. "
                "Verify that the webcam is connected, not used by another app, "
                "and permitted in OS privacy settings."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            raise CameraError(
                f"Camera #{self.camera_index} opened but returned an empty video frame."
            )

        if self.mirror:
            first_frame = cv2.flip(first_frame, 1)

        with self._lock:
            self._cap = cap
            self._latest_frame = first_frame
            self._frame_id = 1
            self._capture_fps = 0.0
            self._last_error = None
            self._running = True

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        """Continuously grab frames from OpenCV without blocking the GUI thread."""
        consecutive_failures = 0
        frame_counter = 0
        fps_window_start = time.perf_counter()

        while self._running:
            cap = self._cap
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._last_error = "Camera connection lost unexpectedly."
                    self._running = False
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    with self._lock:
                        self._last_error = (
                            f"Camera #{self.camera_index} stopped delivering frames "
                            "(device may have been unplugged)."
                        )
                        self._running = False
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)

            frame_counter += 1
            now = time.perf_counter()
            elapsed = now - fps_window_start

            with self._lock:
                self._latest_frame = frame
                self._frame_id += 1
                if elapsed >= 0.5:
                    self._capture_fps = frame_counter / elapsed
                    frame_counter = 0
                    fps_window_start = now

    def get_frame(self) -> Tuple[Optional[np.ndarray], int]:
        """Return a copy of the latest frame and its monotonic frame ID."""
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_id
            return self._latest_frame.copy(), self._frame_id

    def stop(self) -> None:
        """Stop the background thread and release the webcam safely."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._latest_frame = None
            self._capture_fps = 0.0
`,
  },
  {
    path: 'detector.py',
    name: 'detector.py',
    language: 'python',
    summary: 'Pretrained face detector (Ultralytics YOLO, OpenCV YuNet ONNX auto-download, MediaPipe BlazeFace) with IoU tracker.',
    content: `"""Real-time AI face detection (YOLO / OpenCV YuNet / MediaPipe) with IoU tracking.

Strictly performs face detection and geometric frame-to-frame tracking.
Does NOT perform face recognition or identity matching.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BBOX_COLOR_BGR,
    BBOX_TEXT_BG_BGR,
    BBOX_TEXT_COLOR_BGR,
    DEFAULT_CONFIDENCE,
    DEFAULT_NMS_THRESHOLD,
    DEFAULT_SCALE_FACTOR,
    KEYPOINT_COLOR_BGR,
    MODEL_MEDIAPIPE,
    MODEL_YOLO,
    MODEL_YUNET,
    TRACKER_IOU_THRESHOLD,
    TRACKER_MAX_MISSED_FRAMES,
    YOLO_FACE_MODEL_PATH,
    YUNET_MODEL_PATH,
    YUNET_MODEL_URL,
    ensure_directories,
)


@dataclass
class FaceDetection:
    """Single detected human face in a frame."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    track_id: int = 0
    keypoints: List[Tuple[int, int]] = field(default_factory=list)


def compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


class IoUFaceTracker:
    """Lightweight geometric tracker assigning temporary session IDs across frames."""

    def __init__(
        self,
        iou_threshold: float = TRACKER_IOU_THRESHOLD,
        max_missed: int = TRACKER_MAX_MISSED_FRAMES,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, object]] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: List[FaceDetection]) -> List[FaceDetection]:
        if not detections:
            stale = []
            for tid, state in self._tracks.items():
                missed = int(state["missed"]) + 1
                state["missed"] = missed
                if missed > self.max_missed:
                    stale.append(tid)
            for tid in stale:
                del self._tracks[tid]
            return []

        track_ids = list(self._tracks.keys())
        used_tracks = set()
        used_detections = set()

        candidates: List[Tuple[float, int, int]] = []
        for tid in track_ids:
            t_box = self._tracks[tid]["bbox"]
            for d_idx, det in enumerate(detections):
                score = compute_iou(t_box, det.bbox)  # type: ignore[arg-type]
                if score >= self.iou_threshold:
                    candidates.append((score, tid, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, tid, d_idx in candidates:
            if tid in used_tracks or d_idx in used_detections:
                continue
            used_tracks.add(tid)
            used_detections.add(d_idx)
            detections[d_idx].track_id = tid
            self._tracks[tid]["bbox"] = detections[d_idx].bbox
            self._tracks[tid]["missed"] = 0

        stale = []
        for tid in track_ids:
            if tid not in used_tracks:
                missed = int(self._tracks[tid]["missed"]) + 1
                self._tracks[tid]["missed"] = missed
                if missed > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        for d_idx, det in enumerate(detections):
            if d_idx not in used_detections:
                new_id = self._next_id
                self._next_id += 1
                det.track_id = new_id
                self._tracks[new_id] = {"bbox": det.bbox, "missed": 0}

        return detections


class FaceDetector:
    """Unified pretrained face detector supporting YOLO, OpenCV YuNet, and MediaPipe."""

    def __init__(
        self,
        model_name: str = MODEL_YOLO,
        confidence_threshold: float = DEFAULT_CONFIDENCE,
        nms_threshold: float = DEFAULT_NMS_THRESHOLD,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        enable_tracking: bool = True,
    ) -> None:
        ensure_directories()
        self.requested_model = model_name
        self.active_model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.scale_factor = scale_factor
        self.enable_tracking = enable_tracking
        self.status_message = "Initializing detector..."

        self._tracker = IoUFaceTracker()
        self._yolo_model = None
        self._yunet_model = None
        self._mp_detector = None
        self._yunet_input_size: Tuple[int, int] = (0, 0)

        self.load_model(model_name)

    def load_model(self, model_name: str) -> str:
        """Load the requested pretrained face detection backend with graceful fallback."""
        self.requested_model = model_name
        self._tracker.reset()
        self._yolo_model = None
        self._yunet_model = None
        if self._mp_detector is not None:
            self._mp_detector.close()
            self._mp_detector = None

        if model_name == MODEL_YOLO:
            if self._try_load_yolo():
                return self.status_message
            fallback_reason = self.status_message
            self._load_yunet()
            self.status_message = f"{fallback_reason} Running {self.active_model_name}."
            return self.status_message

        if model_name == MODEL_MEDIAPIPE:
            if self._try_load_mediapipe():
                return self.status_message
            fallback_reason = self.status_message
            self._load_yunet()
            self.status_message = f"{fallback_reason} Running {self.active_model_name}."
            return self.status_message

        self._load_yunet()
        return self.status_message

    def _try_load_yolo(self) -> bool:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            self.status_message = "Ultralytics package not installed."
            return False

        if not YOLO_FACE_MODEL_PATH.exists():
            self.status_message = f"Missing {YOLO_FACE_MODEL_PATH.name} in models/."
            return False

        try:
            self._yolo_model = YOLO(str(YOLO_FACE_MODEL_PATH))
            self.active_model_name = MODEL_YOLO
            self.status_message = f"Loaded pretrained {YOLO_FACE_MODEL_PATH.name}."
            return True
        except Exception as exc:
            self.status_message = f"Failed to load YOLO face weights: {exc}"
            return False

    def _try_load_mediapipe(self) -> bool:
        try:
            import mediapipe as mp  # type: ignore
        except ImportError:
            self.status_message = "MediaPipe package not installed."
            return False

        try:
            self._mp_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=self.confidence_threshold,
            )
            self.active_model_name = MODEL_MEDIAPIPE
            self.status_message = "Loaded MediaPipe BlazeFace (Full-Range)."
            return True
        except Exception as exc:
            self.status_message = f"MediaPipe init error: {exc}"
            return False

    def _load_yunet(self) -> None:
        if not YUNET_MODEL_PATH.exists():
            try:
                urllib.request.urlretrieve(YUNET_MODEL_URL, str(YUNET_MODEL_PATH))
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download pretrained YuNet ONNX model to {YUNET_MODEL_PATH}: {exc}"
                ) from exc

        self._yunet_model = cv2.FaceDetectorYN.create(
            model=str(YUNET_MODEL_PATH),
            config="",
            input_size=(320, 320),
            score_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            top_k=5000,
        )
        self._yunet_input_size = (320, 320)
        self.active_model_name = MODEL_YUNET
        self.status_message = "Loaded OpenCV YuNet pretrained face detector."

    def set_confidence_threshold(self, value: float) -> None:
        self.confidence_threshold = max(0.15, min(0.95, float(value)))
        if self._yunet_model is not None:
            self._yunet_model.setScoreThreshold(self.confidence_threshold)

    def set_scale_factor(self, scale: float) -> None:
        self.scale_factor = max(0.4, min(1.0, float(scale)))

    def set_tracking(self, enabled: bool) -> None:
        self.enable_tracking = enabled
        if not enabled:
            self._tracker.reset()

    def detect(self, frame: np.ndarray) -> Tuple[List[FaceDetection], float]:
        """Run real-time face detection on a BGR frame and return detections + ms."""
        start_time = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]

        if self.scale_factor < 0.99:
            proc_w = max(160, int(orig_w * self.scale_factor))
            proc_h = max(120, int(orig_h * self.scale_factor))
            proc_frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
        else:
            proc_w, proc_h = orig_w, orig_h
            proc_frame = frame

        scale_x = orig_w / proc_w
        scale_y = orig_h / proc_h
        raw_detections: List[FaceDetection] = []

        if self.active_model_name == MODEL_YOLO and self._yolo_model is not None:
            results = self._yolo_model.predict(
                source=proc_frame,
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                verbose=False,
            )
            if results:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_list = boxes.xyxy.cpu().numpy()
                    conf_list = boxes.conf.cpu().numpy()
                    for coords, conf in zip(xyxy_list, conf_list):
                        x1 = max(0, min(orig_w - 1, int(coords[0] * scale_x)))
                        y1 = max(0, min(orig_h - 1, int(coords[1] * scale_y)))
                        x2 = max(0, min(orig_w - 1, int(coords[2] * scale_x)))
                        y2 = max(0, min(orig_h - 1, int(coords[3] * scale_y)))
                        if x2 > x1 and y2 > y1:
                            raw_detections.append(
                                FaceDetection(bbox=(x1, y1, x2, y2), confidence=float(conf))
                            )

        elif self.active_model_name == MODEL_MEDIAPIPE and self._mp_detector is not None:
            rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
            result = self._mp_detector.process(rgb)
            if result.detections:
                for det in result.detections:
                    score = float(det.score[0]) if det.score else 0.0
                    if score < self.confidence_threshold:
                        continue
                    rel_box = det.location_data.relative_bounding_box
                    x1 = max(0, int(rel_box.xmin * orig_w))
                    y1 = max(0, int(rel_box.ymin * orig_h))
                    x2 = min(orig_w - 1, int((rel_box.xmin + rel_box.width) * orig_w))
                    y2 = min(orig_h - 1, int((rel_box.ymin + rel_box.height) * orig_h))
                    kps = [
                        (int(kp.x * orig_w), int(kp.y * orig_h))
                        for kp in det.location_data.relative_keypoints
                    ]
                    if x2 > x1 and y2 > y1:
                        raw_detections.append(
                            FaceDetection(bbox=(x1, y1, x2, y2), confidence=score, keypoints=kps)
                        )

        elif self._yunet_model is not None:
            if self._yunet_input_size != (proc_w, proc_h):
                self._yunet_model.setInputSize((proc_w, proc_h))
                self._yunet_input_size = (proc_w, proc_h)
            _, faces = self._yunet_model.detect(proc_frame)
            if faces is not None:
                for face in faces:
                    score = float(face[14])
                    if score < self.confidence_threshold:
                        continue
                    x1 = max(0, min(orig_w - 1, int(face[0] * scale_x)))
                    y1 = max(0, min(orig_h - 1, int(face[1] * scale_y)))
                    x2 = max(0, min(orig_w - 1, int((face[0] + face[2]) * scale_x)))
                    y2 = max(0, min(orig_h - 1, int((face[1] + face[3]) * scale_y)))
                    kps = [
                        (int(face[4] * scale_x), int(face[5] * scale_y)),
                        (int(face[6] * scale_x), int(face[7] * scale_y)),
                        (int(face[8] * scale_x), int(face[9] * scale_y)),
                        (int(face[10] * scale_x), int(face[11] * scale_y)),
                        (int(face[12] * scale_x), int(face[13] * scale_y)),
                    ]
                    if x2 > x1 and y2 > y1:
                        raw_detections.append(
                            FaceDetection(bbox=(x1, y1, x2, y2), confidence=score, keypoints=kps)
                        )

        if self.enable_tracking:
            tracked = self._tracker.update(raw_detections)
        else:
            for idx, det in enumerate(raw_detections, start=1):
                det.track_id = idx
            tracked = raw_detections

        inference_ms = (time.perf_counter() - start_time) * 1000.0
        return tracked, inference_ms

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        detections: List[FaceDetection],
        fps: float,
        show_keypoints: bool = False,
        show_track_id: bool = True,
    ) -> np.ndarray:
        """Render green bounding boxes, confidence percentages, and live HUD overlay."""
        output = frame.copy()
        h, w = output.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), BBOX_COLOR_BGR, 2)

            corner = max(10, min(24, (x2 - x1) // 5))
            thickness = 3
            cv2.line(output, (x1, y1), (x1 + corner, y1), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x1, y1), (x1, y1 + corner), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x2, y1), (x2 - corner, y1), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x2, y1), (x2, y1 + corner), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x1, y2), (x1 + corner, y2), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x1, y2), (x1, y2 - corner), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x2, y2), (x2 - corner, y2), BBOX_COLOR_BGR, thickness)
            cv2.line(output, (x2, y2), (x2, y2 - corner), BBOX_COLOR_BGR, thickness)

            conf_pct = det.confidence * 100.0
            label = (
                f"Face #{det.track_id}  {conf_pct:.1f}%"
                if show_track_id
                else f"Face  {conf_pct:.1f}%"
            )
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            label_y = max(th + 10, y1 - 6)
            cv2.rectangle(
                output,
                (x1, label_y - th - 8),
                (min(w - 1, x1 + tw + 12), label_y + baseline - 2),
                BBOX_TEXT_BG_BGR,
                cv2.FILLED,
            )
            cv2.rectangle(
                output,
                (x1, label_y - th - 8),
                (min(w - 1, x1 + tw + 12), label_y + baseline - 2),
                BBOX_COLOR_BGR,
                1,
            )
            cv2.putText(
                output,
                label,
                (x1 + 6, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                BBOX_TEXT_COLOR_BGR,
                1,
                cv2.LINE_AA,
            )

            if show_keypoints and det.keypoints:
                for kx, ky in det.keypoints:
                    cv2.circle(output, (kx, ky), 3, KEYPOINT_COLOR_BGR, cv2.FILLED)

        hud_text = f"Faces: {len(detections)}  |  FPS: {fps:.1f}"
        (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(output, (14, 14), (28 + hw, 28 + hh), BBOX_TEXT_BG_BGR, cv2.FILLED)
        cv2.rectangle(output, (14, 14), (28 + hw, 28 + hh), BBOX_COLOR_BGR, 1)
        cv2.putText(
            output,
            hud_text,
            (21, 21 + hh),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            BBOX_TEXT_COLOR_BGR,
            2,
            cv2.LINE_AA,
        )
        return output

    @staticmethod
    def crop_faces(
        frame: np.ndarray,
        detections: List[FaceDetection],
        padding_ratio: float = 0.12,
    ) -> List[Tuple[FaceDetection, np.ndarray]]:
        """Extract cleanly padded face crops from the raw frame."""
        h, w = frame.shape[:2]
        crops: List[Tuple[FaceDetection, np.ndarray]] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            pad_x = int((x2 - x1) * padding_ratio)
            pad_y = int((y2 - y1) * padding_ratio)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            if cx2 > cx1 and cy2 > cy1:
                crops.append((det, frame[cy1:cy2, cx1:cx2].copy()))
        return crops
`,
  },
  {
    path: 'database.py',
    name: 'database.py',
    language: 'python',
    summary: 'Thread-safe SQLite detection history store with aggregate statistics and CSV export.',
    content: `"""SQLite persistence layer for detection history and CSV export."""

from __future__ import annotations

import csv
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DB_PATH


class DetectionDatabase:
    """Thread-safe SQLite manager storing detection timestamps, counts, and screenshots."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detection_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    face_count INTEGER NOT NULL,
                    avg_confidence REAL NOT NULL,
                    max_confidence REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    camera_index INTEGER NOT NULL,
                    fps REAL NOT NULL,
                    screenshot_path TEXT DEFAULT ''
                )
                """
            )
            conn.commit()

    def log_detection(
        self,
        face_count: int,
        avg_confidence: float,
        max_confidence: float,
        model_name: str,
        camera_index: int,
        fps: float,
        event_type: str = "live_log",
        screenshot_path: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a detection record and return its row ID."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_history (
                    timestamp, event_type, face_count, avg_confidence,
                    max_confidence, model_name, camera_index, fps, screenshot_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    event_type,
                    int(face_count),
                    round(float(avg_confidence), 4),
                    round(float(max_confidence), 4),
                    str(model_name),
                    int(camera_index),
                    round(float(fps), 2),
                    str(screenshot_path),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_recent_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Fetch most recent detection history rows."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, event_type, face_count, avg_confidence,
                       max_confidence, model_name, camera_index, fps, screenshot_path
                FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Return aggregate history counters for dashboard reporting."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    COALESCE(MAX(face_count), 0) AS peak_faces,
                    COALESCE(AVG(avg_confidence), 0.0) AS mean_confidence
                FROM detection_history
                """
            ).fetchone()
            return dict(row) if row else {
                "total_records": 0,
                "peak_faces": 0,
                "mean_confidence": 0.0,
            }

    def export_to_csv(self, output_path: Path) -> int:
        """Export all detection history rows to a CSV file and return row count."""
        rows = self.get_recent_history(limit=100_000)
        fieldnames = [
            "id",
            "timestamp",
            "event_type",
            "face_count",
            "avg_confidence",
            "max_confidence",
            "model_name",
            "camera_index",
            "fps",
            "screenshot_path",
        ]
        with open(output_path, mode="w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    def clear_history(self) -> None:
        """Remove all logged history entries."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM detection_history")
            conn.commit()
`,
  },
  {
    path: 'main.py',
    name: 'main.py',
    language: 'python',
    summary: 'Complete CustomTkinter dark-navy GUI dashboard connecting camera, AI face detector, and SQLite history.',
    content: `"""Real-Time AI Face Detection Dashboard using CustomTkinter, OpenCV, and SQLite."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import List, Optional

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from camera import CameraError, CameraManager, list_available_cameras
from config import (
    AUTO_LOG_INTERVAL_SECONDS,
    AVAILABLE_MODELS,
    DEFAULT_CONFIDENCE,
    DEFAULT_SCALE_FACTOR,
    DETECTED_FACES_DIR,
    GUI_UPDATE_INTERVAL_MS,
    MODEL_YOLO,
    SCREENSHOTS_DIR,
    THEME,
    ensure_directories,
)
from database import DetectionDatabase
from detector import FaceDetection, FaceDetector


class FaceDetectionApp(ctk.CTk):
    """Main dark-navy AI face detection desktop application."""

    def __init__(self) -> None:
        super().__init__()
        ensure_directories()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Real-Time AI Face Detection System")
        self.geometry("1380x860")
        self.minsize(1160, 740)
        self.configure(fg_color=THEME["bg_root"])

        self.db = DetectionDatabase()
        self.camera = CameraManager()
        self.detector = FaceDetector(
            model_name=MODEL_YOLO,
            confidence_threshold=DEFAULT_CONFIDENCE,
            scale_factor=DEFAULT_SCALE_FACTOR,
            enable_tracking=True,
        )

        self._available_cameras: List[int] = list_available_cameras()
        self._last_processed_frame_id: int = -1
        self._current_raw_frame: Optional[np.ndarray] = None
        self._current_annotated_frame: Optional[np.ndarray] = None
        self._current_detections: List[FaceDetection] = []
        self._peak_faces: int = 0
        self._display_fps: float = 0.0
        self._fps_timestamps: List[float] = []
        self._last_auto_log_time: float = 0.0
        self._last_logged_count: int = -1
        self._current_ctk_image: Optional[ctk.CTkImage] = None
        self._after_job: Optional[str] = None

        self._build_layout()
        self._refresh_history_table()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1, minsize=340)
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=3)
        self.grid_rowconfigure(2, weight=2)

        self._build_header()
        self._build_video_panel()
        self._build_stats_and_controls_panel()
        self._build_history_panel()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"],
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(14, 8))
        header.grid_columnconfigure(0, weight=1)

        title_block = ctk.CTkFrame(header, fg_color="transparent")
        title_block.grid(row=0, column=0, sticky="w", padx=18, pady=12)

        ctk.CTkLabel(
            title_block,
            text="Real-Time AI Face Detection Dashboard",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=THEME["text_primary"],
        ).pack(anchor="w")

        self.model_status_label = ctk.CTkLabel(
            title_block,
            text=self.detector.status_message,
            font=ctk.CTkFont(size=12),
            text_color=THEME["text_secondary"],
        )
        self.model_status_label.pack(anchor="w", pady=(2, 0))

        right_status = ctk.CTkFrame(header, fg_color="transparent")
        right_status.grid(row=0, column=1, sticky="e", padx=18, pady=12)

        self.camera_status_label = ctk.CTkLabel(
            right_status,
            text="Camera: Disconnected",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=THEME["text_secondary"],
        )
        self.camera_status_label.pack(side="left", padx=(0, 14))

        ctk.CTkButton(
            right_status,
            text="Refresh Cameras",
            width=130,
            height=34,
            corner_radius=8,
            fg_color=THEME["bg_input"],
            hover_color=THEME["border"],
            text_color=THEME["text_primary"],
            command=self._refresh_cameras,
        ).pack(side="left")

    def _build_video_panel(self) -> None:
        video_card = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"],
        )
        video_card.grid(row=1, column=0, sticky="nsew", padx=(16, 8), pady=8)
        video_card.grid_columnconfigure(0, weight=1)
        video_card.grid_rowconfigure(0, weight=1)
        video_card.grid_rowconfigure(1, weight=0)

        self.video_display = ctk.CTkLabel(
            video_card,
            text="Camera Idle\\nClick 'Start Camera' to begin real-time AI face detection.",
            font=ctk.CTkFont(size=15),
            text_color=THEME["text_secondary"],
            fg_color="#050912",
            corner_radius=10,
        )
        self.video_display.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 10))

        action_bar = ctk.CTkFrame(video_card, fg_color="transparent")
        action_bar.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 14))

        self.start_btn = ctk.CTkButton(
            action_bar,
            text="Start Camera",
            height=38,
            corner_radius=8,
            fg_color=THEME["accent_blue"],
            hover_color=THEME["accent_blue_hover"],
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._start_camera,
        )
        self.start_btn.pack(side="left", padx=(0, 10))

        self.stop_btn = ctk.CTkButton(
            action_bar,
            text="Stop Camera",
            height=38,
            corner_radius=8,
            fg_color=THEME["accent_red"],
            hover_color=THEME["accent_red_hover"],
            font=ctk.CTkFont(size=13, weight="bold"),
            state="disabled",
            command=self._stop_camera,
        )
        self.stop_btn.pack(side="left", padx=(0, 10))

        self.screenshot_btn = ctk.CTkButton(
            action_bar,
            text="Capture Screenshot",
            height=38,
            corner_radius=8,
            fg_color=THEME["accent_blue"],
            hover_color=THEME["accent_blue_hover"],
            font=ctk.CTkFont(size=13),
            state="disabled",
            command=self._capture_screenshot,
        )
        self.screenshot_btn.pack(side="left", padx=(0, 10))

        self.save_faces_btn = ctk.CTkButton(
            action_bar,
            text="Save Detected Faces",
            height=38,
            corner_radius=8,
            fg_color=THEME["accent_green_dark"],
            hover_color=THEME["accent_green"],
            font=ctk.CTkFont(size=13),
            state="disabled",
            command=self._save_detected_faces,
        )
        self.save_faces_btn.pack(side="left")

    def _build_stats_and_controls_panel(self) -> None:
        side_card = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"],
        )
        side_card.grid(row=1, column=1, sticky="nsew", padx=(8, 16), pady=8)
        side_card.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            side_card,
            text="Live Detection Statistics",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=THEME["text_primary"],
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(14, 10))

        self.total_faces_val = self._create_metric_tile(
            side_card, "Total Faces", "0", THEME["accent_green"], row=1, col=0
        )
        self.confidence_val = self._create_metric_tile(
            side_card, "Avg Confidence", "0.0%", THEME["accent_green"], row=1, col=1
        )
        self.fps_val = self._create_metric_tile(
            side_card, "Live FPS", "0.0", THEME["text_primary"], row=2, col=0
        )
        self.peak_faces_val = self._create_metric_tile(
            side_card, "Peak Faces", "0", THEME["text_primary"], row=2, col=1
        )

        controls = ctk.CTkFrame(side_card, fg_color="transparent")
        controls.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=16, pady=(12, 14))
        controls.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            controls,
            text="Camera Device",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=THEME["text_secondary"],
        ).grid(row=0, column=0, sticky="w")

        cam_options = [f"Camera {idx}" for idx in self._available_cameras] or ["Camera 0 (Default)"]
        self.camera_var = ctk.StringVar(value=cam_options[0])
        self.camera_menu = ctk.CTkOptionMenu(
            controls,
            values=cam_options,
            variable=self.camera_var,
            fg_color=THEME["bg_input"],
            button_color=THEME["accent_blue"],
            button_hover_color=THEME["accent_blue_hover"],
            command=self._on_camera_selected,
        )
        self.camera_menu.grid(row=1, column=0, sticky="ew", pady=(4, 10))

        ctk.CTkLabel(
            controls,
            text="Detection Model",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=THEME["text_secondary"],
        ).grid(row=2, column=0, sticky="w")

        self.model_var = ctk.StringVar(value=self.detector.active_model_name)
        self.model_menu = ctk.CTkOptionMenu(
            controls,
            values=AVAILABLE_MODELS,
            variable=self.model_var,
            fg_color=THEME["bg_input"],
            button_color=THEME["accent_blue"],
            button_hover_color=THEME["accent_blue_hover"],
            command=self._on_model_changed,
        )
        self.model_menu.grid(row=3, column=0, sticky="ew", pady=(4, 10))

        conf_header = ctk.CTkFrame(controls, fg_color="transparent")
        conf_header.grid(row=4, column=0, sticky="ew")
        ctk.CTkLabel(
            conf_header,
            text="Confidence Threshold",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=THEME["text_secondary"],
        ).pack(side="left")
        self.conf_slider_label = ctk.CTkLabel(
            conf_header,
            text=f"{int(DEFAULT_CONFIDENCE * 100)}%",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=THEME["accent_green"],
        )
        self.conf_slider_label.pack(side="right")

        self.conf_slider = ctk.CTkSlider(
            controls,
            from_=0.20,
            to=0.95,
            number_of_steps=75,
            progress_color=THEME["accent_green"],
            button_color=THEME["accent_blue"],
            button_hover_color=THEME["accent_blue_hover"],
            command=self._on_confidence_changed,
        )
        self.conf_slider.set(DEFAULT_CONFIDENCE)
        self.conf_slider.grid(row=5, column=0, sticky="ew", pady=(4, 10))

        ctk.CTkLabel(
            controls,
            text="Inference Resolution Scale",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=THEME["text_secondary"],
        ).grid(row=6, column=0, sticky="w")

        self.scale_var = ctk.StringVar(value="75% (Balanced)")
        self.scale_menu = ctk.CTkOptionMenu(
            controls,
            values=["100% (Max Accuracy)", "75% (Balanced)", "50% (Max FPS)"],
            variable=self.scale_var,
            fg_color=THEME["bg_input"],
            button_color=THEME["accent_blue"],
            button_hover_color=THEME["accent_blue_hover"],
            command=self._on_scale_changed,
        )
        self.scale_menu.grid(row=7, column=0, sticky="ew", pady=(4, 10))

        toggles = ctk.CTkFrame(controls, fg_color="transparent")
        toggles.grid(row=8, column=0, sticky="ew", pady=(4, 0))

        self.tracking_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            toggles,
            text="Face Tracking (IDs)",
            variable=self.tracking_var,
            progress_color=THEME["accent_green"],
            command=lambda: self.detector.set_tracking(self.tracking_var.get()),
        ).pack(side="left", padx=(0, 12))

        self.keypoints_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            toggles,
            text="Landmarks",
            variable=self.keypoints_var,
            progress_color=THEME["accent_green"],
        ).pack(side="left")

    def _create_metric_tile(
        self, parent: ctk.CTkFrame, label: str, initial: str, color: str, row: int, col: int
    ) -> ctk.CTkLabel:
        tile = ctk.CTkFrame(
            parent,
            fg_color=THEME["bg_card_alt"],
            corner_radius=10,
            border_width=1,
            border_color=THEME["border"],
        )
        padx = (16, 6) if col == 0 else (6, 16)
        tile.grid(row=row, column=col, sticky="ew", padx=padx, pady=5)

        ctk.CTkLabel(
            tile,
            text=label,
            font=ctk.CTkFont(size=11),
            text_color=THEME["text_secondary"],
        ).pack(anchor="w", padx=12, pady=(8, 0))

        value_lbl = ctk.CTkLabel(
            tile,
            text=initial,
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=color,
        )
        value_lbl.pack(anchor="w", padx=12, pady=(2, 8))
        return value_lbl

    def _build_history_panel(self) -> None:
        history_card = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_card"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"],
        )
        history_card.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=16, pady=(8, 16))
        history_card.grid_columnconfigure(0, weight=1)
        history_card.grid_rowconfigure(1, weight=1)

        top_row = ctk.CTkFrame(history_card, fg_color="transparent")
        top_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))

        ctk.CTkLabel(
            top_row,
            text="Detection History (SQLite)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=THEME["text_primary"],
        ).pack(side="left")

        ctk.CTkButton(
            top_row,
            text="Clear History",
            width=115,
            height=32,
            corner_radius=8,
            fg_color=THEME["bg_input"],
            hover_color=THEME["accent_red"],
            command=self._clear_history,
        ).pack(side="right", padx=(8, 0))

        ctk.CTkButton(
            top_row,
            text="Export CSV",
            width=115,
            height=32,
            corner_radius=8,
            fg_color=THEME["accent_blue"],
            hover_color=THEME["accent_blue_hover"],
            command=self._export_csv,
        ).pack(side="right")

        self.history_scroll = ctk.CTkScrollableFrame(
            history_card,
            fg_color="#09101F",
            corner_radius=8,
        )
        self.history_scroll.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 14))
        for col_idx, weight in enumerate((2, 1, 1, 1, 2, 1, 3)):
            self.history_scroll.grid_columnconfigure(col_idx, weight=weight)

    def _selected_camera_index(self) -> int:
        raw = self.camera_var.get()
        for token in raw.split():
            if token.isdigit():
                return int(token)
        return 0

    def _refresh_cameras(self) -> None:
        self._available_cameras = list_available_cameras()
        options = [f"Camera {idx}" for idx in self._available_cameras] or ["Camera 0 (Default)"]
        self.camera_menu.configure(values=options)
        self.camera_var.set(options[0])
        if not self._available_cameras:
            messagebox.showwarning(
                "No Webcam Detected",
                "No active camera devices were found. Connect a webcam and try again.",
            )

    def _start_camera(self) -> None:
        cam_index = self._selected_camera_index()
        try:
            self.camera.start(camera_index=cam_index)
        except CameraError as exc:
            self.camera_status_label.configure(
                text="Camera: Error", text_color=THEME["accent_red"]
            )
            messagebox.showerror("Camera Connection Error", str(exc))
            return

        self._peak_faces = 0
        self._fps_timestamps.clear()
        self._last_processed_frame_id = -1
        self._last_auto_log_time = 0.0
        self._last_logged_count = -1

        self.camera_status_label.configure(
            text=f"Camera #{cam_index}: Live", text_color=THEME["accent_green"]
        )
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.screenshot_btn.configure(state="normal")
        self.save_faces_btn.configure(state="normal")
        self._schedule_frame_update()

    def _stop_camera(self) -> None:
        if self._after_job is not None:
            self.after_cancel(self._after_job)
            self._after_job = None

        self.camera.stop()
        self._current_raw_frame = None
        self._current_annotated_frame = None
        self._current_detections = []
        self._display_fps = 0.0

        self.camera_status_label.configure(
            text="Camera: Disconnected", text_color=THEME["text_secondary"]
        )
        self.video_display.configure(
            image=None,
            text="Camera Stopped\\nClick 'Start Camera' to resume real-time detection.",
        )
        self.total_faces_val.configure(text="0")
        self.confidence_val.configure(text="0.0%")
        self.fps_val.configure(text="0.0")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.screenshot_btn.configure(state="disabled")
        self.save_faces_btn.configure(state="disabled")

    def _on_camera_selected(self, _value: str) -> None:
        if self.camera.is_running:
            self._stop_camera()
            self._start_camera()

    def _on_model_changed(self, selected: str) -> None:
        try:
            msg = self.detector.load_model(selected)
            self.model_var.set(self.detector.active_model_name)
            self.model_status_label.configure(text=msg)
        except Exception as exc:
            messagebox.showerror("Model Loading Error", str(exc))

    def _on_confidence_changed(self, value: float) -> None:
        self.detector.set_confidence_threshold(value)
        self.conf_slider_label.configure(text=f"{int(round(value * 100))}%")

    def _on_scale_changed(self, choice: str) -> None:
        if choice.startswith("100%"):
            self.detector.set_scale_factor(1.0)
        elif choice.startswith("50%"):
            self.detector.set_scale_factor(0.5)
        else:
            self.detector.set_scale_factor(0.75)

    def _schedule_frame_update(self) -> None:
        if not self.camera.is_running:
            err = self.camera.last_error
            if err:
                self._stop_camera()
                messagebox.showerror("Webcam Disconnected", err)
            return

        frame, frame_id = self.camera.get_frame()
        if frame is not None and frame_id != self._last_processed_frame_id:
            self._last_processed_frame_id = frame_id
            self._process_and_render(frame)

        self._after_job = self.after(GUI_UPDATE_INTERVAL_MS, self._schedule_frame_update)

    def _process_and_render(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        self._fps_timestamps.append(now)
        self._fps_timestamps = [t for t in self._fps_timestamps if now - t <= 1.0]
        self._display_fps = float(len(self._fps_timestamps))

        detections, _inference_ms = self.detector.detect(frame)
        annotated = self.detector.annotate_frame(
            frame=frame,
            detections=detections,
            fps=self._display_fps,
            show_keypoints=self.keypoints_var.get(),
            show_track_id=self.tracking_var.get(),
        )

        self._current_raw_frame = frame
        self._current_annotated_frame = annotated
        self._current_detections = detections

        face_count = len(detections)
        avg_conf = (
            sum(d.confidence for d in detections) / face_count if face_count > 0 else 0.0
        )
        max_conf = max((d.confidence for d in detections), default=0.0)
        if face_count > self._peak_faces:
            self._peak_faces = face_count

        self.total_faces_val.configure(text=str(face_count))
        self.confidence_val.configure(text=f"{avg_conf * 100:.1f}%")
        self.fps_val.configure(text=f"{self._display_fps:.1f}")
        self.peak_faces_val.configure(text=str(self._peak_faces))

        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        target_w = max(640, self.video_display.winfo_width() - 16)
        target_h = max(360, self.video_display.winfo_height() - 16)
        img_w, img_h = pil_img.size
        ratio = min(target_w / img_w, target_h / img_h)
        disp_size = (max(1, int(img_w * ratio)), max(1, int(img_h * ratio)))

        self._current_ctk_image = ctk.CTkImage(
            light_image=pil_img, dark_image=pil_img, size=disp_size
        )
        self.video_display.configure(image=self._current_ctk_image, text="")

        if face_count > 0 and (
            now - self._last_auto_log_time >= AUTO_LOG_INTERVAL_SECONDS
            or face_count != self._last_logged_count
        ):
            self._last_auto_log_time = now
            self._last_logged_count = face_count
            self.db.log_detection(
                face_count=face_count,
                avg_confidence=avg_conf,
                max_confidence=max_conf,
                model_name=self.detector.active_model_name,
                camera_index=self.camera.camera_index,
                fps=self._display_fps,
                event_type="auto_log",
            )
            self._refresh_history_table()

    def _capture_screenshot(self) -> None:
        if self._current_annotated_frame is None:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = SCREENSHOTS_DIR / f"screenshot_{stamp}.png"
        cv2.imwrite(str(filepath), self._current_annotated_frame)

        face_count = len(self._current_detections)
        avg_conf = (
            sum(d.confidence for d in self._current_detections) / face_count
            if face_count
            else 0.0
        )
        max_conf = max((d.confidence for d in self._current_detections), default=0.0)
        self.db.log_detection(
            face_count=face_count,
            avg_confidence=avg_conf,
            max_confidence=max_conf,
            model_name=self.detector.active_model_name,
            camera_index=self.camera.camera_index,
            fps=self._display_fps,
            event_type="screenshot",
            screenshot_path=filepath.name,
        )
        self._refresh_history_table()
        messagebox.showinfo("Screenshot Saved", f"Saved screenshot to:\\n{filepath}")

    def _save_detected_faces(self) -> None:
        if self._current_raw_frame is None or not self._current_detections:
            messagebox.showinfo(
                "No Faces Detected",
                "No faces are currently detected in the live frame to save.",
            )
            return

        crops = self.detector.crop_faces(self._current_raw_frame, self._current_detections)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_files: List[str] = []
        for idx, (det, crop) in enumerate(crops, start=1):
            filename = f"face_{stamp}_id{det.track_id}_{idx}.png"
            cv2.imwrite(str(DETECTED_FACES_DIR / filename), crop)
            saved_files.append(filename)

        avg_conf = sum(d.confidence for d in self._current_detections) / len(self._current_detections)
        max_conf = max(d.confidence for d in self._current_detections)
        self.db.log_detection(
            face_count=len(saved_files),
            avg_confidence=avg_conf,
            max_confidence=max_conf,
            model_name=self.detector.active_model_name,
            camera_index=self.camera.camera_index,
            fps=self._display_fps,
            event_type="saved_faces",
            screenshot_path=f"{len(saved_files)} face crop(s)",
        )
        self._refresh_history_table()
        messagebox.showinfo(
            "Detected Faces Saved",
            f"Saved {len(saved_files)} cropped face image(s) to:\\n{DETECTED_FACES_DIR}",
        )

    def _export_csv(self) -> None:
        default_name = f"face_detection_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        dest = filedialog.asksaveasfilename(
            title="Export Detection History to CSV",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv")],
        )
        if not dest:
            return
        count = self.db.export_to_csv(Path(dest))
        messagebox.showinfo("CSV Export Complete", f"Exported {count} record(s) to:\\n{dest}")

    def _clear_history(self) -> None:
        if messagebox.askyesno("Clear Detection History", "Delete all records from SQLite history?"):
            self.db.clear_history()
            self._refresh_history_table()

    def _refresh_history_table(self) -> None:
        for widget in self.history_scroll.winfo_children():
            widget.destroy()

        headers = ["Timestamp", "Event", "Faces", "Avg Conf", "Model", "FPS", "Saved Output"]
        for col, title in enumerate(headers):
            ctk.CTkLabel(
                self.history_scroll,
                text=title,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=THEME["text_secondary"],
                anchor="w",
            ).grid(row=0, column=col, sticky="ew", padx=8, pady=(4, 6))

        rows = self.db.get_recent_history(limit=40)
        if not rows:
            ctk.CTkLabel(
                self.history_scroll,
                text="No detection records logged yet. Start the camera to record activity.",
                font=ctk.CTkFont(size=12),
                text_color=THEME["text_muted"],
            ).grid(row=1, column=0, columnspan=len(headers), sticky="w", padx=8, pady=12)
            return

        for row_idx, rec in enumerate(rows, start=1):
            values = [
                rec["timestamp"],
                rec["event_type"],
                str(rec["face_count"]),
                f"{rec['avg_confidence'] * 100:.1f}%",
                rec["model_name"],
                f"{rec['fps']:.1f}",
                rec["screenshot_path"] or "-",
            ]
            for col_idx, val in enumerate(values):
                color = THEME["accent_green"] if col_idx in (2, 3) else THEME["text_primary"]
                ctk.CTkLabel(
                    self.history_scroll,
                    text=val,
                    font=ctk.CTkFont(size=12),
                    text_color=color,
                    anchor="w",
                ).grid(row=row_idx, column=col_idx, sticky="ew", padx=8, pady=3)

    def _on_close(self) -> None:
        self._stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = FaceDetectionApp()
    app.mainloop()
`,
  },
  {
    path: 'requirements.txt',
    name: 'requirements.txt',
    language: 'text',
    summary: 'Pinned compatible Python dependencies for OpenCV, Ultralytics YOLO, MediaPipe, CustomTkinter, and Pillow.',
    content: `opencv-python>=4.9.0.80
numpy>=1.26.0,<2.0.0
customtkinter>=5.2.2
Pillow>=10.3.0
ultralytics>=8.2.0
mediapipe>=0.10.14
`,
  },
  {
    path: 'README.md',
    name: 'README.md',
    language: 'markdown',
    summary: 'Complete installation, model download, execution instructions, and troubleshooting documentation.',
    content: `# Real-Time AI Face Detection System Using Webcam

A modular desktop computer vision application built with Python, OpenCV, Ultralytics YOLO / OpenCV YuNet / MediaPipe, CustomTkinter, and SQLite. It detects and tracks multiple human faces in real time without performing identity recognition.

## Project Structure

\`\`\`text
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
\`\`\`

## Installation

\`\`\`bash
python -m venv venv
# Windows:
.\\venv\\Scripts\\Activate.ps1
# macOS / Linux:
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

## Model Setup (Detection Only — No Face Recognition)

1. **YOLO Face Weights (Recommended)**: Place a pretrained YOLOv8 face detection checkpoint at \`models/yolov8n-face.pt\`.
2. **OpenCV YuNet ONNX (Automatic Zero-Config Fallback)**: If \`yolov8n-face.pt\` is absent, the app automatically downloads OpenCV's official \`face_detection_yunet_2023mar.onnx\` into \`models/\`.
3. **MediaPipe BlazeFace**: Selectable anytime from the GUI Model dropdown.

## Running the Application

\`\`\`bash
python main.py
\`\`\`

## Troubleshooting

- **Camera fails to open**: Close Zoom/Teams/browser tabs using the webcam, grant OS camera permissions, and click **Refresh Cameras**.
- **Low FPS on CPU**: Lower **Inference Resolution Scale** to \`50% (Max FPS)\` or choose \`OpenCV YuNet (ONNX)\`.
- **Missing Tkinter on Linux**: Run \`sudo apt-get install python3-tk\`.
`,
  },
];

export async function downloadPythonProjectZip(): Promise<void> {
  const zip = new JSZip();
  const root = zip.folder('RealTimeAIFaceDetection');
  if (!root) return;

  for (const file of PYTHON_PROJECT_FILES) {
    root.file(file.path, file.content);
  }
  for (const dir of PYTHON_PROJECT_DIRECTORIES) {
    root.folder(dir)?.file('.gitkeep', '');
  }

  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'RealTimeAIFaceDetection.zip';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
