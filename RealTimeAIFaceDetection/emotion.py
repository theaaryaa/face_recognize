"""Real-time 12-emotion facial expression detector using MediaPipe FaceLandmarker blendshapes.

Classifies 12 distinct facial expressions in real time:
Happy, Excited, Surprised, Angry, Sad, Fearful, Disgusted, Contempt,
Confused, Playful, Sleepy, and Neutral — with optional resting-neutral calibration.
"""

from __future__ import annotations

import urllib.request
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    FACE_LANDMARKER_MODEL_PATH,
    FACE_LANDMARKER_MODEL_URL,
    ensure_directories,
)

ALL_EMOTIONS = (
    "Happy",
    "Excited",
    "Neutral",
    "Surprised",
    "Angry",
    "Sad",
    "Fearful",
    "Disgusted",
    "Contempt",
    "Confused",
    "Playful",
    "Sleepy",
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def classify_blendshapes(
    blendshapes: Dict[str, float],
    baseline: Optional[Dict[str, float]] = None,
) -> Tuple[str, float, Dict[str, float]]:
    """Map 52 ARKit facial blendshape weights to (emotion_label, confidence, score_map)."""
    if not blendshapes:
        empty_scores = {label: (1.0 if label == "Neutral" else 0.0) for label in ALL_EMOTIONS}
        return "Neutral", 1.0, empty_scores

    def g(name: str) -> float:
        val = float(blendshapes.get(name, 0.0))
        if not baseline:
            return val
        return max(0.0, val - float(baseline.get(name, 0.0)) * 0.85)

    def pair(left_name: str, right_name: str) -> float:
        l_val = g(left_name)
        r_val = g(right_name)
        return ((l_val + r_val) / 2.0) * 0.7 + max(l_val, r_val) * 0.3

    blink_l = g("eyeBlinkLeft")
    blink_r = g("eyeBlinkRight")
    blink = (blink_l + blink_r) / 2.0
    min_blink = min(blink_l, blink_r)
    wink_diff = abs(blink_l - blink_r)

    smile_l = g("mouthSmileLeft")
    smile_r = g("mouthSmileRight")
    smile = pair("mouthSmileLeft", "mouthSmileRight")
    smile_asym = abs(smile_l - smile_r)
    min_smile = min(smile_l, smile_r)

    cheek_squint = max(0.0, pair("cheekSquintLeft", "cheekSquintRight") - blink * 0.25)
    dimple_l = g("mouthDimpleLeft")
    dimple_r = g("mouthDimpleRight")
    mouth_dimple = pair("mouthDimpleLeft", "mouthDimpleRight")
    dimple_asym = abs(dimple_l - dimple_r)

    brow_down = pair("browDownLeft", "browDownRight")
    brow_inner_up = g("browInnerUp")
    brow_outer_l = g("browOuterUpLeft")
    brow_outer_r = g("browOuterUpRight")
    brow_outer_up = pair("browOuterUpLeft", "browOuterUpRight")
    brow_asym = abs(brow_outer_l - brow_outer_r)

    eye_wide = pair("eyeWideLeft", "eyeWideRight")
    eye_squint = max(0.0, pair("eyeSquintLeft", "eyeSquintRight") - blink * 0.35)

    jaw_open = g("jawOpen")
    jaw_forward = g("jawForward")
    mouth_frown = pair("mouthFrownLeft", "mouthFrownRight")
    mouth_press = pair("mouthPressLeft", "mouthPressRight")
    mouth_stretch = pair("mouthStretchLeft", "mouthStretchRight")
    mouth_upper_up = pair("mouthUpperUpLeft", "mouthUpperUpRight")
    mouth_lower_down = pair("mouthLowerDownLeft", "mouthLowerDownRight")
    mouth_shrug_lower = g("mouthShrugLower")
    mouth_shrug_upper = g("mouthShrugUpper")
    mouth_pucker = g("mouthPucker")
    mouth_side = max(g("mouthLeft"), g("mouthRight"))

    sneer_l = g("noseSneerLeft")
    sneer_r = g("noseSneerRight")
    nose_sneer = pair("noseSneerLeft", "noseSneerRight")
    sneer_asym = abs(sneer_l - sneer_r)

    inner_brow_sad = max(0.0, brow_inner_up - brow_outer_up * 0.55)
    expressive_jaw = max(0.0, jaw_open - 0.12)
    non_smile_eye_squint = max(0.0, eye_squint - smile * 0.75)

    # 1. Happy
    happy = _clamp01(
        smile * 1.20
        + cheek_squint * 0.30
        + mouth_dimple * 0.20
        - mouth_frown * 0.45
        - brow_down * 0.20
        - ((jaw_open - 0.24) * 0.65 if (smile >= 0.40 and jaw_open >= 0.30) else 0.0)
    )

    # 2. Excited (big open-mouth laugh / cheer)
    excited = (
        _clamp01(
            smile * 0.78
            + max(0.0, jaw_open - 0.18) * 1.20
            + cheek_squint * 0.26
            + brow_outer_up * 0.22
            - brow_down * 0.45
        )
        if (smile >= 0.36 and jaw_open >= 0.24)
        else 0.0
    )

    # 3. Surprised
    surprised = _clamp01(
        brow_outer_up * 0.68
        + brow_inner_up * 0.32
        + eye_wide * 0.72
        + expressive_jaw * 0.85
        - brow_down * 0.55
        - mouth_stretch * 0.35
        - smile * 0.38
    )

    # 4. Angry
    angry = _clamp01(
        brow_down * 1.05
        + non_smile_eye_squint * 0.24
        + mouth_press * 0.42
        + jaw_forward * 0.26
        + mouth_shrug_upper * 0.16
        + nose_sneer * 0.15
        - smile * 1.15
        - cheek_squint * 0.35
        - brow_outer_up * 0.35
    )

    # 5. Sad
    sad = _clamp01(
        mouth_frown * 1.35
        + inner_brow_sad * 0.85
        + mouth_shrug_lower * 0.42
        + mouth_shrug_upper * 0.18
        + mouth_pucker * 0.12
        - smile * 1.00
        - eye_wide * 0.35
        - max(0.0, jaw_open - 0.18) * 0.45
        - nose_sneer * 0.25
    )

    # 6. Fearful
    fearful = _clamp01(
        eye_wide * 0.68
        + brow_inner_up * 0.52
        + mouth_stretch * 1.15
        + mouth_lower_down * 0.32
        + max(0.0, jaw_open - 0.10) * 0.22
        - smile * 0.75
    )

    # 7. Disgusted
    disgusted = _clamp01(
        nose_sneer * 1.35
        + mouth_upper_up * 0.72
        + mouth_shrug_upper * 0.45
        + mouth_frown * 0.25
        - smile * 1.05
        - cheek_squint * 0.30
        - eye_wide * 0.25
    )

    # 8. Contempt (unilateral smirk)
    contempt = (
        _clamp01(
            smile_asym * 1.55 + dimple_asym * 0.55 + sneer_asym * 0.35 - min_smile * 0.90
        )
        if (smile_asym >= 0.18 and min_smile < 0.32)
        else 0.0
    )

    # 9. Confused (asymmetric brow / brow knit + mouth pucker or side pull)
    confused = _clamp01(
        brow_asym * 1.35
        + min(brow_down, brow_inner_up) * 1.05
        + mouth_pucker * 0.48
        + mouth_side * 0.65
        - smile * 0.90
        - eye_wide * 0.30
    )

    # 10. Playful (deliberate single-eye wink + smile or cheeky pucker)
    playful = (
        _clamp01(wink_diff * 1.35 + smile * 0.38 + mouth_pucker * 0.32 - brow_down * 0.45)
        if (wink_diff >= 0.32 and min_blink < 0.32)
        else 0.0
    )

    # 11. Sleepy (heavy drooping eyelids or relaxed yawn)
    sleepy = (
        _clamp01(
            max(0.0, min_blink - 0.26) * 1.65
            + (jaw_open * 0.55 if (jaw_open >= 0.42 and min_blink >= 0.22) else 0.0)
            - smile * 0.55
            - brow_down * 0.45
            - eye_wide * 0.50
        )
        if (min_blink >= 0.34 or (jaw_open >= 0.42 and min_blink >= 0.22 and brow_outer_up < 0.20))
        else 0.0
    )

    raw_scores = {
        "Happy": happy,
        "Excited": excited,
        "Surprised": surprised,
        "Angry": angry,
        "Sad": sad,
        "Fearful": fearful,
        "Disgusted": disgusted,
        "Contempt": contempt,
        "Confused": confused,
        "Playful": playful,
        "Sleepy": sleepy,
        "Neutral": 0.0,
    }

    non_neutral_max = max(v for k, v in raw_scores.items() if k != "Neutral")
    # 12. Neutral
    raw_scores["Neutral"] = _clamp01(0.45 - non_neutral_max * 0.95)

    best_emotion = "Neutral"
    best_raw = raw_scores["Neutral"]
    for label, score in raw_scores.items():
        if label == "Neutral":
            continue
        if score >= 0.24 and score > best_raw:
            best_raw = score
            best_emotion = label

    shaped = {label: pow(raw_scores[label], 1.35) for label in ALL_EMOTIONS}
    total = sum(shaped.values())
    if total > 0.0:
        norm_scores = {label: round(shaped[label] / total, 4) for label in ALL_EMOTIONS}
    else:
        norm_scores = {label: (1.0 if label == "Neutral" else 0.0) for label in ALL_EMOTIONS}

    if best_emotion == "Neutral":
        confidence = _clamp01(max(0.58, 1.0 - non_neutral_max * 0.85))
    else:
        confidence = _clamp01(min(0.99, max(norm_scores[best_emotion], 0.50 + best_raw * 0.49)))

    return best_emotion, round(confidence, 4), norm_scores


def dominant_emotion_from_detections(emotions: List[str]) -> str:
    """Return the most frequent detected emotion label in a frame, or empty string."""
    filtered = [e for e in emotions if e]
    if not filtered:
        return ""
    counts: Dict[str, int] = {}
    for label in filtered:
        counts[label] = counts.get(label, 0) + 1
    return max(counts.items(), key=lambda item: item[1])[0]


class EmotionDetector:
    """Per-face 12-emotion classifier powered by MediaPipe FaceLandmarker."""

    def __init__(self, ema_alpha: float = 0.48, hysteresis: float = 0.04) -> None:
        ensure_directories()
        self._landmarker = None
        self._mp = None
        self._ema_alpha = ema_alpha
        self._hysteresis = hysteresis
        self._track_scores: Dict[int, Dict[str, float]] = {}
        self._track_winners: Dict[int, str] = {}
        self._neutral_baseline: Optional[Dict[str, float]] = None
        self._last_raw_blendshapes: Optional[Dict[str, float]] = None
        self.available = False
        self.status_message = "Emotion detector inactive."
        self._load()

    @property
    def is_calibrated(self) -> bool:
        return self._neutral_baseline is not None

    def calibrate_neutral(self) -> bool:
        """Capture the latest detected face's blendshapes as the resting neutral baseline."""
        if not self._last_raw_blendshapes:
            return False
        self._neutral_baseline = dict(self._last_raw_blendshapes)
        self._track_scores.clear()
        self._track_winners.clear()
        return True

    def reset_neutral(self) -> None:
        """Clear resting-neutral baseline calibration."""
        self._neutral_baseline = None
        self._track_scores.clear()
        self._track_winners.clear()

    def _load(self) -> None:
        try:
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore
        except ImportError:
            self.status_message = "MediaPipe Tasks unavailable; emotion detection disabled."
            return

        if not FACE_LANDMARKER_MODEL_PATH.exists():
            try:
                urllib.request.urlretrieve(
                    FACE_LANDMARKER_MODEL_URL, str(FACE_LANDMARKER_MODEL_PATH)
                )
            except Exception as exc:
                self.status_message = f"Could not download face_landmarker.task: {exc}"
                return

        try:
            base_options = mp_python.BaseOptions(
                model_asset_path=str(FACE_LANDMARKER_MODEL_PATH)
            )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.25,
                min_face_presence_confidence=0.25,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
            self.available = True
            self.status_message = "Loaded MediaPipe FaceLandmarker (12 emotions / 52 blendshapes)."
        except Exception as exc:
            self.status_message = f"FaceLandmarker init error: {exc}"
            self.available = False

    def _smooth_prediction(
        self,
        track_id: int,
        label: str,
        confidence: float,
        scores: Dict[str, float],
    ) -> Tuple[str, float]:
        if track_id <= 0:
            return label, confidence

        prev_scores = self._track_scores.get(track_id)
        if prev_scores is None:
            blended = dict(scores)
            prev_winner = label
        else:
            blended = {}
            total = 0.0
            for key in ALL_EMOTIONS:
                val = self._ema_alpha * scores.get(key, 0.0) + (
                    1.0 - self._ema_alpha
                ) * prev_scores.get(key, 0.0)
                blended[key] = val
                total += val
            if total > 0.0:
                blended = {k: v / total for k, v in blended.items()}
            prev_winner = self._track_winners.get(track_id, label)

        winner = prev_winner
        best_eff = blended.get(prev_winner, 0.0) + (self._hysteresis if prev_scores else 0.0)
        for key in ALL_EMOTIONS:
            eff = blended.get(key, 0.0) + (
                self._hysteresis if prev_scores and key == prev_winner else 0.0
            )
            if eff > best_eff:
                best_eff = eff
                winner = key

        self._track_scores[track_id] = blended
        self._track_winners[track_id] = winner
        if len(self._track_scores) > 32:
            oldest_key = next(iter(self._track_scores))
            self._track_scores.pop(oldest_key, None)
            self._track_winners.pop(oldest_key, None)

        out_conf = _clamp01(
            max(
                blended.get(winner, 0.0),
                confidence if winner == label else blended.get(winner, 0.0) * 0.95,
            )
        )
        return winner, round(out_conf, 4)

    def predict_for_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        track_id: int = 0,
    ) -> Tuple[str, float]:
        """Classify 12 emotions on a 1:1 letterboxed square crop around bbox."""
        if not self.available or self._landmarker is None or self._mp is None:
            return "", 0.0

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0
        side = max(bw, bh) * 2.0

        ideal_x1 = int(round(cx - side / 2.0))
        ideal_y1 = int(round(cy - side / 2.0))
        ideal_x2 = int(round(cx + side / 2.0))
        ideal_y2 = int(round(cy + side / 2.0))

        sx = max(0, ideal_x1)
        sy = max(0, ideal_y1)
        ex = min(w, ideal_x2)
        ey = min(h, ideal_y2)
        if ex - sx < 20 or ey - sy < 20:
            return "", 0.0

        crop = frame_bgr[sy:ey, sx:ex]
        pad_left = max(0, sx - ideal_x1)
        pad_top = max(0, sy - ideal_y1)
        pad_right = max(0, ideal_x2 - ex)
        pad_bottom = max(0, ideal_y2 - ey)
        if pad_left or pad_top or pad_right or pad_bottom:
            crop = cv2.copyMakeBorder(
                crop,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(12, 9, 5),
            )

        square = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self._landmarker.detect(mp_image)
            if not result.face_blendshapes:
                return "", 0.0
            categories = result.face_blendshapes[0]
            scores = {cat.category_name: float(cat.score) for cat in categories}
            self._last_raw_blendshapes = scores
            label, conf, norm_scores = classify_blendshapes(
                scores, baseline=self._neutral_baseline
            )
            return self._smooth_prediction(track_id, label, conf, norm_scores)
        except Exception:
            return "", 0.0

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
