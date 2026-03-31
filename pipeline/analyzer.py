"""
Climb AI — Pipeline Analyser (Orchestrator)
=============================================
Wires together:  input → pose estimation → landmark extraction →
metric computation → visualisation → output.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from config.settings import CFG, AppConfig
from core.pose_estimator import PoseEstimator
from core.landmark_extractor import LandmarkExtractor, ExtractedLandmarks
from metrics.base_metric import BaseMetric, MetricResult
from metrics.hip_wall_distance import HipWallDistance
from visualization.overlay import Overlay


class PoseAnalyzer:
    """
    Main orchestrator.

    Usage
    -----
    >>> analyzer = PoseAnalyzer()
    >>> analyzer.run()          # blocks until video ends or user quits
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._cfg = config or CFG
        self._estimator = PoseEstimator(self._cfg.mediapipe)
        self._extractor = LandmarkExtractor()
        self._overlay = Overlay(self._cfg.visualization)

        # Register metrics — add new ones here as they're built
        self._metrics: List[BaseMetric] = [
            HipWallDistance(self._cfg.wall, self._cfg.hip_wall),
        ]

        # CSV logger state
        self._csv_file = None
        self._csv_writer = None

    # ── public API ────────────────────────────────────────────────────────
    def run(self) -> None:
        """Open the video source and loop until finished."""
        source = self._resolve_source(self._cfg.pipeline.input_source)
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        # Grab frame dimensions for the optional video writer
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or self._cfg.pipeline.fps_target
        writer = self._make_writer(w, h, fps)

        if self._cfg.pipeline.log_csv:
            self._open_csv()

        frame_idx = 0
        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                results, annotated = self.process_frame(frame)
                self._log_results(frame_idx, results)

                if writer is not None:
                    writer.write(annotated)

                if self._cfg.pipeline.show_preview:
                    try:
                        cv2.imshow("Climb AI — Wall Pose Analysis", annotated)
                        # Use waitKeyEx for better WSLg/GTK compatibility
                        key = cv2.waitKeyEx(1)
                        if key & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        # Fallback: disable preview if backend can't render
                        print("[warn] cv2.imshow failed — disabling preview, output.mp4 still recording.")
                        self._cfg.pipeline.show_preview = False

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            self._close_csv()
            self._estimator.close()

    def process_frame(
        self, frame: np.ndarray
    ) -> tuple[List[MetricResult], np.ndarray]:
        """
        Run the full pipeline on a single frame.

        Returns ``(metric_results, annotated_frame)``.
        """
        h, w = frame.shape[:2]

        # 1. Pose estimation
        pose_results = self._estimator.process(frame)

        # 2. Landmark extraction
        landmarks = self._extractor.extract(pose_results, (h, w))

        # 3. Compute every registered metric
        metric_results: List[MetricResult] = []
        if landmarks is not None:
            for metric in self._metrics:
                result = metric.compute(landmarks)
                if result is not None:
                    metric_results.append(result)

        # 4. Visualise
        annotated = self._overlay.draw(frame, landmarks, metric_results)

        return metric_results, annotated

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _resolve_source(raw: str) -> int | str:
        """Turn ``"0"`` into ``int(0)`` for webcam, else keep as path."""
        try:
            return int(raw)
        except ValueError:
            return raw

    def _make_writer(
        self, w: int, h: int, fps: float
    ) -> Optional[cv2.VideoWriter]:
        out = self._cfg.pipeline.output_path
        if not out:
            return None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(out, fourcc, fps, (w, h))

    # ── CSV logging ──────────────────────────────────────────────────────
    def _open_csv(self) -> None:
        path = Path(self._cfg.pipeline.csv_path)
        self._csv_file = open(path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["frame", "timestamp", "metric", "value", "zone", "message"])

    def _log_results(self, frame_idx: int, results: List[MetricResult]) -> None:
        if self._csv_writer is None:
            return
        ts = time.time()
        for r in results:
            self._csv_writer.writerow([
                frame_idx, f"{ts:.3f}", r.name, r.value, r.zone.value, r.message
            ])

    def _close_csv(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
