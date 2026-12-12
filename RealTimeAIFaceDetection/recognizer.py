"""Local named face identification engine backed by known_faces/ reference photos.

Supports:
  1. OpenCV SFace ONNX (face_recognition_sface_2021dec.onnx, auto-downloaded to models/)
  2. Built-in 128-D lighting-normalized spatial luminance/gradient/chrominance fallback
     so photo enrollment & real-time identification work even offline.

How to enroll people:
  - Click "Add Known Face" in the GUI to choose a photo and type the person's name, OR
  - Drop images directly into known_faces/<Name>.jpg or known_faces/<Name>/*.jpg.
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    DEFAULT_FALLBACK_ID_THRESHOLD,
    DEFAULT_SFACE_THRESHOLD,
    KNOWN_FACES_DIR,
    SFACE_MODEL_PATH,
    SFACE_MODEL_URL,
    YUNET_MODEL_PATH,
    ensure_directories,
)

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _clean_person_name(raw_name: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", raw_name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _slug_filename(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_\- ]+", "", name).strip().replace(" ", "_")
    return slug or "Person"


def _extract_fallback_descriptor(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute a 128-D L2-normalized spatial luminance, gradient, and chrominance vector."""
    resized = cv2.resize(crop_bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = resized[:, :, 0]
    g = resized[:, :, 1]
    r = resized[:, :, 2]

    lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_mean = float(lum.mean())
    lum_std = max(8.0, float(lum.std()))
    norm_lum = (lum - lum_mean) / lum_std

    # 8x8 mean normalized luminance (64 dims)
    lum_blocks = norm_lum.reshape(8, 4, 8, 4).mean(axis=(1, 3)).flatten()

    # 4x4 gradient magnitude & signed orientation (32 dims)
    gx = cv2.Sobel(norm_lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_lum, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_blocks = mag.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()
    ori_blocks = (gx - gy).reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten() * 0.5

    # 4x4 lighting-normalized chrominance (32 dims)
    rg = (r - g) / 255.0
    yb = (0.5 * (r + g) - b) / 255.0
    rg_blocks = rg.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()
    yb_blocks = yb.reshape(4, 8, 4, 8).mean(axis=(1, 3)).flatten()

    vec = np.concatenate(
        [
            lum_blocks * 1.15,
            mag_blocks * 0.90,
            ori_blocks * 0.55,
            rg_blocks * 0.80,
            yb_blocks * 0.80,
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else vec


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a.flatten().astype(np.float32)
    b = vec_b.flatten().astype(np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceIdentifier:
    """Identifies faces locally against named reference photos stored in known_faces/."""

    def __init__(
        self,
        known_dir: Path = KNOWN_FACES_DIR,
        sface_threshold: float = DEFAULT_SFACE_THRESHOLD,
        fallback_threshold: float = DEFAULT_FALLBACK_ID_THRESHOLD,
    ) -> None:
        ensure_directories()
        self.known_dir = Path(known_dir)
        self.sface_threshold = sface_threshold
        self.fallback_threshold = fallback_threshold

        self._sface = None
        self._yunet = None
        self._using_sface = False
        self._gallery: Dict[str, List[np.ndarray]] = {}
        self.status_message = "Face ID initializing..."

        self._init_models()
        self.reload_known_faces()

    @property
    def known_count(self) -> int:
        return len(self._gallery)

    @property
    def known_names(self) -> List[str]:
        return sorted(self._gallery.keys())

    def _init_models(self) -> None:
        if hasattr(cv2, "FaceRecognizerSF"):
            if not SFACE_MODEL_PATH.exists():
                try:
                    urllib.request.urlretrieve(SFACE_MODEL_URL, str(SFACE_MODEL_PATH))
                except Exception:
                    pass
            if SFACE_MODEL_PATH.exists():
                try:
                    self._sface = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
                    self._using_sface = True
                except Exception:
                    self._sface = None
                    self._using_sface = False

        if YUNET_MODEL_PATH.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    model=str(YUNET_MODEL_PATH),
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.50,
                    nms_threshold=0.35,
                    top_k=500,
                )
            except Exception:
                self._yunet = None

        if self._using_sface:
            self.status_message = "Face ID ready (OpenCV SFace ONNX)."
        else:
            self.status_message = "Face ID ready (128-D local descriptor)."

    def _detect_primary_face_row(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self._yunet is None:
            return None
        h, w = image_bgr.shape[:2]
        if w < 24 or h < 24:
            return None
        try:
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(image_bgr)
            if faces is not None and len(faces) > 0:
                best_idx = int(np.argmax(faces[:, 2] * faces[:, 3]))
                return faces[best_idx]
        except Exception:
            return None
        return None

    def _extract_embedding_from_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))
            crop = frame_bgr[y1:y2, x1:x2]
        else:
            face_row = self._detect_primary_face_row(frame_bgr)
            if face_row is not None:
                if self._using_sface and self._sface is not None:
                    try:
                        aligned = self._sface.alignCrop(frame_bgr, face_row)
                        return self._sface.feature(aligned).copy()
                    except Exception:
                        pass
                fx, fy, fw, fh = [int(v) for v in face_row[:4]]
                x1, y1 = max(0, fx), max(0, fy)
                x2, y2 = min(w, fx + fw), min(h, fy + fh)
                crop = frame_bgr[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame_bgr
            else:
                crop = frame_bgr

        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None

        if self._using_sface and self._sface is not None:
            try:
                aligned = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
                return self._sface.feature(aligned).copy()
            except Exception:
                pass

        return _extract_fallback_descriptor(crop)

    def reload_known_faces(self) -> int:
        """Scan known_faces/ and rebuild in-memory face descriptors."""
        self._gallery.clear()
        if not self.known_dir.exists():
            return 0

        entries: List[Tuple[str, Path]] = []
        for item in sorted(self.known_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                person_name = _clean_person_name(item.stem)
                if person_name:
                    entries.append((person_name, item))
            elif item.is_dir():
                person_name = _clean_person_name(item.name)
                if not person_name:
                    continue
                for img_path in sorted(item.iterdir()):
                    if img_path.is_file() and img_path.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                        entries.append((person_name, img_path))

        for name, img_path in entries:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            emb = self._extract_embedding_from_crop(img, bbox=None)
            if emb is not None:
                self._gallery.setdefault(name, []).append(emb)

        return self.known_count

    def enroll_image_file(self, person_name: str, source_path: Path) -> Tuple[bool, str]:
        """Copy a named reference photo into known_faces/<Name>/ and enroll its embedding."""
        clean_name = _clean_person_name(person_name)
        if not clean_name:
            return False, "Please enter a valid person name."

        src = Path(source_path)
        if not src.exists() or src.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            return False, "Unsupported or missing image file."

        img = cv2.imread(str(src))
        if img is None:
            return False, "Could not decode the selected image file."

        emb = self._extract_embedding_from_crop(img, bbox=None)
        if emb is None:
            return False, "Could not extract facial features from that image."

        person_dir = self.known_dir / _slug_filename(clean_name)
        person_dir.mkdir(parents=True, exist_ok=True)
        existing_count = len(list(person_dir.glob("*")))
        dest_path = person_dir / f"{_slug_filename(clean_name)}_{existing_count + 1}{src.suffix.lower()}"
        shutil.copy2(src, dest_path)

        self._gallery.setdefault(clean_name, []).append(emb)
        return True, f"Enrolled {clean_name} ({dest_path.name})."

    def identify_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[str, float]:
        """Match a detected face bounding box against enrolled known_faces/ people."""
        if not self._gallery:
            return "", 0.0

        emb = self._extract_embedding_from_crop(frame_bgr, bbox=bbox)
        if emb is None:
            return "", 0.0

        threshold = self.sface_threshold if self._using_sface else self.fallback_threshold
        best_name = ""
        best_score = -1.0

        for name, ref_list in self._gallery.items():
            for ref in ref_list:
                if self._using_sface and self._sface is not None:
                    try:
                        score = float(
                            self._sface.match(
                                emb, ref, cv2.FaceRecognizerSF_FR_COSINE
                            )
                        )
                    except Exception:
                        score = _cosine_similarity(emb, ref)
                else:
                    score = _cosine_similarity(emb, ref)
                if score > best_score:
                    best_score = score
                    best_name = name

        if best_score >= threshold and best_name:
            return best_name, round(max(0.0, min(1.0, best_score)), 4)
        return "", 0.0
