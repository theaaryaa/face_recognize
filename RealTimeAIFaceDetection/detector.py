"""Real-time AI face detection (YOLO / OpenCV YuNet / MediaPipe), 12 emotions, and local face ID."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BBOX_COLOR_BGR,
    BBOX_IDENTIFIED_BGR,
    BBOX_TEXT_BG_BGR,
    BBOX_TEXT_COLOR_BGR,
    DEFAULT_CONFIDENCE,
    DEFAULT_ENABLE_RECOGNITION,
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

from emotion import EmotionDetector, dominant_emotion_from_detections
from recognizer import FaceIdentifier


@dataclass
class FaceDetection:
    """Single detected human face in a frame."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    track_id: int = 0
    keypoints: List[Tuple[int, int]] = field(default_factory=list)
    emotion: str = ""
    emotion_confidence: float = 0.0
    person_name: str = ""
    match_score: float = 0.0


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
        enable_emotions: bool = True,
        enable_recognition: bool = DEFAULT_ENABLE_RECOGNITION,
    ) -> None:
        ensure_directories()
        self.requested_model = model_name
        self.active_model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.scale_factor = scale_factor
        self.enable_tracking = enable_tracking
        self.enable_emotions = enable_emotions
        self.enable_recognition = enable_recognition
        self.status_message = "Initializing detector..."

        self._tracker = IoUFaceTracker()
        self._emotion_detector = EmotionDetector()
        self._identifier = FaceIdentifier()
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

    def set_emotions(self, enabled: bool) -> None:
        self.enable_emotions = enabled

    def set_recognition(self, enabled: bool) -> None:
        self.enable_recognition = enabled

    def add_known_face(self, person_name: str, image_path: Path) -> Tuple[bool, str]:
        return self._identifier.enroll_image_file(person_name, image_path)

    def reload_known_faces(self) -> int:
        return self._identifier.reload_known_faces()

    @property
    def known_face_count(self) -> int:
        return self._identifier.known_count

    def calibrate_neutral(self) -> bool:
        return self._emotion_detector.calibrate_neutral()

    def reset_neutral(self) -> None:
        self._emotion_detector.reset_neutral()

    @property
    def is_neutral_calibrated(self) -> bool:
        return self._emotion_detector.is_calibrated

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

        if self.enable_emotions and self._emotion_detector.available:
            for det in tracked:
                emotion_label, emotion_conf = self._emotion_detector.predict_for_bbox(
                    frame, det.bbox, track_id=det.track_id
                )
                det.emotion = emotion_label
                det.emotion_confidence = emotion_conf

        if self.enable_recognition and self._identifier.known_count > 0:
            scored_matches: List[Tuple[float, int, str]] = []
            for idx, det in enumerate(tracked):
                person_name, match_score = self._identifier.identify_crop(frame, det.bbox)
                if person_name:
                    scored_matches.append((match_score, idx, person_name))
            scored_matches.sort(key=lambda item: item[0], reverse=True)
            used_names = set()
            for match_score, idx, person_name in scored_matches:
                key = person_name.strip().lower()
                if key in used_names:
                    continue
                used_names.add(key)
                tracked[idx].person_name = person_name
                tracked[idx].match_score = match_score

        inference_ms = (time.perf_counter() - start_time) * 1000.0
        return tracked, inference_ms

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        detections: List[FaceDetection],
        fps: float,
        show_keypoints: bool = False,
        show_track_id: bool = True,
        show_emotions: bool = True,
        show_names: bool = True,
    ) -> np.ndarray:
        """Render bounding boxes (sky-blue for named matches, green for unnamed), emotions, and HUD."""
        output = frame.copy()
        h, w = output.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            is_named = bool(show_names and det.person_name)
            box_color = BBOX_IDENTIFIED_BGR if is_named else BBOX_COLOR_BGR
            cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2)

            corner = max(10, min(24, (x2 - x1) // 5))
            thickness = 3
            cv2.line(output, (x1, y1), (x1 + corner, y1), box_color, thickness)
            cv2.line(output, (x1, y1), (x1, y1 + corner), box_color, thickness)
            cv2.line(output, (x2, y1), (x2 - corner, y1), box_color, thickness)
            cv2.line(output, (x2, y1), (x2, y1 + corner), box_color, thickness)
            cv2.line(output, (x1, y2), (x1 + corner, y2), box_color, thickness)
            cv2.line(output, (x1, y2), (x1, y2 - corner), box_color, thickness)
            cv2.line(output, (x2, y2), (x2 - corner, y2), box_color, thickness)
            cv2.line(output, (x2, y2), (x2, y2 - corner), box_color, thickness)

            conf_pct = det.confidence * 100.0
            if is_named:
                id_part = det.person_name
            else:
                id_part = f"Face #{det.track_id}" if show_track_id else "Face"
            emotion_part = f" | {det.emotion}" if (show_emotions and det.emotion) else ""
            label = f"{id_part}{emotion_part}  {conf_pct:.0f}%"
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
                box_color,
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

        dominant = (
            dominant_emotion_from_detections([d.emotion for d in detections])
            if show_emotions
            else ""
        )
        mood_part = f"  |  Mood: {dominant}" if dominant else ""
        hud_text = f"Faces: {len(detections)}  |  FPS: {fps:.1f}{mood_part}"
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
