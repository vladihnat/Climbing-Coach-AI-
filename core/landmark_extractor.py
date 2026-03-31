"""
Climb AI — Landmark Extractor
===============================
Pulls the raw MediaPipe landmark proto into clean NumPy arrays that
every downstream metric can consume without knowing MediaPipe internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import mediapipe as mp
import numpy as np

# Convenience alias for the landmark enum
_PoseLandmark = mp.solutions.pose.PoseLandmark

# Landmarks we care about (extend as new metrics are added)
_KEY_LANDMARKS: Dict[str, _PoseLandmark] = {
    "left_hip":       _PoseLandmark.LEFT_HIP,
    "right_hip":      _PoseLandmark.RIGHT_HIP,
    "left_shoulder":  _PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": _PoseLandmark.RIGHT_SHOULDER,
    "left_knee":      _PoseLandmark.LEFT_KNEE,
    "right_knee":     _PoseLandmark.RIGHT_KNEE,
    "left_ankle":     _PoseLandmark.LEFT_ANKLE,
    "right_ankle":    _PoseLandmark.RIGHT_ANKLE,
    "left_wrist":     _PoseLandmark.LEFT_WRIST,
    "right_wrist":    _PoseLandmark.RIGHT_WRIST,
    "nose":           _PoseLandmark.NOSE,
}


@dataclass
class ExtractedLandmarks:
    """
    Container returned by :class:`LandmarkExtractor`.

    Attributes
    ----------
    normalized : dict[str, np.ndarray]
        ``{name: [x, y, z]}`` in MediaPipe's 0-1 normalised space.
    pixel : dict[str, np.ndarray]
        ``{name: [px_x, px_y]}`` in actual frame pixel coordinates.
    visibility : dict[str, float]
        Per-landmark visibility score (0 → occluded, 1 → fully visible).
    frame_shape : tuple[int, int]
        ``(height, width)`` of the source frame.
    """
    normalized: Dict[str, np.ndarray]
    pixel: Dict[str, np.ndarray]
    visibility: Dict[str, float]
    frame_shape: Tuple[int, int]


class LandmarkExtractor:
    """Stateless transformer: MediaPipe results → :class:`ExtractedLandmarks`."""

    def __init__(self, key_landmarks: Optional[Dict[str, _PoseLandmark]] = None):
        self._keys = key_landmarks or _KEY_LANDMARKS

    def extract(
        self,
        results: object,
        frame_shape: Tuple[int, int],
    ) -> Optional[ExtractedLandmarks]:
        """
        Parameters
        ----------
        results
            Output of :meth:`PoseEstimator.process`.
        frame_shape
            ``(height, width)`` of the frame that was analysed.

        Returns *None* when landmarks are missing.
        """
        if results is None or results.pose_landmarks is None:
            return None

        h, w = frame_shape
        landmarks = results.pose_landmarks.landmark

        normalized: Dict[str, np.ndarray] = {}
        pixel: Dict[str, np.ndarray] = {}
        visibility: Dict[str, float] = {}

        for name, lm_enum in self._keys.items():
            lm = landmarks[lm_enum.value]
            normalized[name] = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
            pixel[name] = np.array([int(lm.x * w), int(lm.y * h)], dtype=np.int32)
            visibility[name] = float(lm.visibility)

        return ExtractedLandmarks(
            normalized=normalized,
            pixel=pixel,
            visibility=visibility,
            frame_shape=frame_shape,
        )

    def mid_point(
        self,
        landmarks: ExtractedLandmarks,
        name_a: str,
        name_b: str,
        space: str = "normalized",
    ) -> np.ndarray:
        """Return the midpoint between two named landmarks."""
        source = landmarks.normalized if space == "normalized" else landmarks.pixel
        return (source[name_a] + source[name_b]) / 2.0
