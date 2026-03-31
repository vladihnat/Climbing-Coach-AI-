"""
Climb AI — Pose Estimator
==========================
Thin wrapper around MediaPipe Pose so the rest of the codebase never
imports mediapipe directly.  Swapping the backbone later (e.g. to
MoveNet or a custom model) means changing only this file.
"""

from __future__ import annotations

from typing import Optional

import mediapipe as mp
import numpy as np

from config.settings import CFG, MediaPipeConfig


class PoseEstimator:
    """Initialise once, call :meth:`process` per frame."""

    def __init__(self, config: Optional[MediaPipeConfig] = None) -> None:
        self._cfg = config or CFG.mediapipe
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=self._cfg.static_image_mode,
            model_complexity=self._cfg.model_complexity,
            smooth_landmarks=self._cfg.smooth_landmarks,
            enable_segmentation=self._cfg.enable_segmentation,
            min_detection_confidence=self._cfg.min_detection_confidence,
            min_tracking_confidence=self._cfg.min_tracking_confidence,
        )

    # ── public API ────────────────────────────────────────────────────────
    def process(self, frame_bgr: np.ndarray) -> Optional[object]:
        """
        Run pose estimation on a single BGR frame.

        Returns
        -------
        results
            The raw MediaPipe ``Pose.process`` output (contains
            ``.pose_landmarks``, ``.pose_world_landmarks``, etc.) or
            *None* if no pose was detected.
        """
        frame_rgb = frame_bgr[:, :, ::-1]  # BGR → RGB
        results = self._pose.process(frame_rgb)
        if results.pose_landmarks is None:
            return None
        return results

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._pose.close()

    # context‑manager support
    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
