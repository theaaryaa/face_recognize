"""Real-Time AI Face Detection Dashboard using CustomTkinter, OpenCV, and SQLite."""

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
            text="Camera Idle\nClick 'Start Camera' to begin real-time AI face detection.",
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
        self.save_faces_btn.pack(side="left", padx=(0, 10))

        self.add_known_btn = ctk.CTkButton(
            action_bar,
            text=f"Add Known Face ({self.detector.known_face_count})",
            height=38,
            corner_radius=8,
            fg_color=THEME["bg_input"],
            hover_color=THEME["border"],
            border_width=1,
            border_color=THEME["accent_sky"],
            text_color=THEME["accent_sky"],
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._add_known_face,
        )
        self.add_known_btn.pack(side="left", padx=(0, 10))

        self.calibrate_btn = ctk.CTkButton(
            action_bar,
            text="Calibrate Neutral",
            height=38,
            corner_radius=8,
            fg_color=THEME["bg_input"],
            hover_color=THEME["border"],
            text_color=THEME["text_primary"],
            font=ctk.CTkFont(size=12),
            command=self._toggle_neutral_calibration,
        )
        self.calibrate_btn.pack(side="left")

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
        self.emotion_val = self._create_metric_tile(
            side_card, "Dominant Emotion", "-", "#38BDF8", row=2, col=0
        )
        self.fps_val = self._create_metric_tile(
            side_card, "Live FPS / Peak", "0.0 / 0", THEME["text_primary"], row=2, col=1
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
            text="Tracking",
            variable=self.tracking_var,
            progress_color=THEME["accent_green"],
            command=lambda: self.detector.set_tracking(self.tracking_var.get()),
        ).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=2)

        self.emotions_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            toggles,
            text="12 Emotions",
            variable=self.emotions_var,
            progress_color=THEME["accent_sky"],
            command=lambda: self.detector.set_emotions(self.emotions_var.get()),
        ).grid(row=0, column=1, sticky="w", pady=2)

        self.recognition_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            toggles,
            text="Identify Faces",
            variable=self.recognition_var,
            progress_color=THEME["accent_sky"],
            command=lambda: self.detector.set_recognition(self.recognition_var.get()),
        ).grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(4, 0))

        self.keypoints_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            toggles,
            text="Landmarks",
            variable=self.keypoints_var,
            progress_color=THEME["accent_green"],
        ).grid(row=1, column=1, sticky="w", pady=(4, 0))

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
        for col_idx, weight in enumerate((2, 1, 1, 1, 2, 1, 2, 1, 2)):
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
            text="Camera Stopped\nClick 'Start Camera' to resume real-time detection.",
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
        show_emotions = self.emotions_var.get()
        show_names = self.recognition_var.get()
        annotated = self.detector.annotate_frame(
            frame=frame,
            detections=detections,
            fps=self._display_fps,
            show_keypoints=self.keypoints_var.get(),
            show_track_id=self.tracking_var.get(),
            show_emotions=show_emotions,
            show_names=show_names,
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

        emotions = [d.emotion for d in detections if d.emotion]
        dominant_emotion = (
            max(set(emotions), key=emotions.count) if (show_emotions and emotions) else ""
        )
        identified_names = sorted({d.person_name for d in detections if d.person_name})
        identified_str = ", ".join(identified_names)

        self.total_faces_val.configure(text=str(face_count))
        self.confidence_val.configure(text=f"{avg_conf * 100:.1f}%")
        self.emotion_val.configure(
            text=dominant_emotion
            if show_emotions and dominant_emotion
            else ("Off" if not show_emotions else "-")
        )
        self.fps_val.configure(text=f"{self._display_fps:.1f} / {self._peak_faces}")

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
                dominant_emotion=dominant_emotion,
                identified_faces=identified_str,
            )
            self._refresh_history_table()

    def _add_known_face(self) -> None:
        image_path = filedialog.askopenfilename(
            title="Select Reference Face Photo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not image_path:
            return
        dialog = ctk.CTkInputDialog(
            text="Enter the person's name for this photo:",
            title="Enroll Known Face",
        )
        person_name = dialog.get_input()
        if not person_name or not person_name.strip():
            return
        ok, message = self.detector.add_known_face(person_name.strip(), Path(image_path))
        self.add_known_btn.configure(
            text=f"Add Known Face ({self.detector.known_face_count})"
        )
        if ok:
            messagebox.showinfo("Face Enrolled", message)
        else:
            messagebox.showwarning("Enrollment Failed", message)

    def _toggle_neutral_calibration(self) -> None:
        if self.detector.is_neutral_calibrated:
            self.detector.reset_neutral()
            self.calibrate_btn.configure(text="Calibrate Neutral")
            return
        if self.detector.calibrate_neutral():
            self.calibrate_btn.configure(text="Reset Neutral")
            messagebox.showinfo(
                "Neutral Calibrated",
                "Captured your resting expression as Neutral baseline for all 12 emotions.",
            )
        else:
            messagebox.showinfo(
                "No Face Active",
                "Start the camera and look at the lens with a relaxed face before calibrating.",
            )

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
        emotions = [d.emotion for d in self._current_detections if d.emotion]
        dominant_emotion = max(set(emotions), key=emotions.count) if emotions else ""
        identified_str = ", ".join(
            sorted({d.person_name for d in self._current_detections if d.person_name})
        )
        self.db.log_detection(
            face_count=face_count,
            avg_confidence=avg_conf,
            max_confidence=max_conf,
            model_name=self.detector.active_model_name,
            camera_index=self.camera.camera_index,
            fps=self._display_fps,
            event_type="screenshot",
            screenshot_path=filepath.name,
            dominant_emotion=dominant_emotion,
            identified_faces=identified_str,
        )
        self._refresh_history_table()
        messagebox.showinfo("Screenshot Saved", f"Saved screenshot to:\n{filepath}")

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
            name_slug = f"_{det.person_name.replace(' ', '_')}" if det.person_name else ""
            emotion_slug = f"_{det.emotion.lower()}" if det.emotion else ""
            filename = f"face_{stamp}_id{det.track_id}{name_slug}{emotion_slug}_{idx}.png"
            cv2.imwrite(str(DETECTED_FACES_DIR / filename), crop)
            saved_files.append(filename)

        avg_conf = sum(d.confidence for d in self._current_detections) / len(self._current_detections)
        max_conf = max(d.confidence for d in self._current_detections)
        emotions = [d.emotion for d in self._current_detections if d.emotion]
        dominant_emotion = max(set(emotions), key=emotions.count) if emotions else ""
        identified_str = ", ".join(
            sorted({d.person_name for d in self._current_detections if d.person_name})
        )
        self.db.log_detection(
            face_count=len(saved_files),
            avg_confidence=avg_conf,
            max_confidence=max_conf,
            model_name=self.detector.active_model_name,
            camera_index=self.camera.camera_index,
            fps=self._display_fps,
            event_type="saved_faces",
            screenshot_path=f"{len(saved_files)} face crop(s)",
            dominant_emotion=dominant_emotion,
            identified_faces=identified_str,
        )
        self._refresh_history_table()
        messagebox.showinfo(
            "Detected Faces Saved",
            f"Saved {len(saved_files)} cropped face image(s) to:\n{DETECTED_FACES_DIR}",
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
        messagebox.showinfo("CSV Export Complete", f"Exported {count} record(s) to:\n{dest}")

    def _clear_history(self) -> None:
        if messagebox.askyesno("Clear Detection History", "Delete all records from SQLite history?"):
            self.db.clear_history()
            self._refresh_history_table()

    def _refresh_history_table(self) -> None:
        for widget in self.history_scroll.winfo_children():
            widget.destroy()

        headers = [
            "Timestamp",
            "Event",
            "Faces",
            "Emotion",
            "Identified",
            "Avg Conf",
            "Model",
            "FPS",
            "Saved Output",
        ]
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
                rec.get("dominant_emotion") or "-",
                rec.get("identified_faces") or "-",
                f"{rec['avg_confidence'] * 100:.1f}%",
                rec["model_name"],
                f"{rec['fps']:.1f}",
                rec["screenshot_path"] or "-",
            ]
            for col_idx, val in enumerate(values):
                color = (
                    THEME["accent_green"]
                    if col_idx in (2, 5)
                    else (THEME["accent_sky"] if col_idx in (3, 4) else THEME["text_primary"])
                )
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
