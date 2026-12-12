"""SQLite persistence layer for detection history and CSV export."""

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
                    dominant_emotion TEXT DEFAULT '',
                    identified_faces TEXT DEFAULT '',
                    avg_confidence REAL NOT NULL,
                    max_confidence REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    camera_index INTEGER NOT NULL,
                    fps REAL NOT NULL,
                    screenshot_path TEXT DEFAULT ''
                )
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(detection_history)").fetchall()
            }
            if "dominant_emotion" not in existing_cols:
                conn.execute(
                    "ALTER TABLE detection_history ADD COLUMN dominant_emotion TEXT DEFAULT ''"
                )
            if "identified_faces" not in existing_cols:
                conn.execute(
                    "ALTER TABLE detection_history ADD COLUMN identified_faces TEXT DEFAULT ''"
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
        dominant_emotion: str = "",
        identified_faces: str = "",
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a detection record and return its row ID."""
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_history (
                    timestamp, event_type, face_count, dominant_emotion, identified_faces,
                    avg_confidence, max_confidence, model_name, camera_index, fps, screenshot_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    event_type,
                    int(face_count),
                    str(dominant_emotion),
                    str(identified_faces),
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
                SELECT id, timestamp, event_type, face_count, dominant_emotion, identified_faces,
                       avg_confidence, max_confidence, model_name, camera_index, fps, screenshot_path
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
            "dominant_emotion",
            "identified_faces",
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
