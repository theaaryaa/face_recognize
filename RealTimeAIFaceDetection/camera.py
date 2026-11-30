"""Thread-safe webcam capture manager with device discovery and error handling."""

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
