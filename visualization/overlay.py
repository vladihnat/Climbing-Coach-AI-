"""
Climb AI — Visualisation Overlay
==================================
Draws pose landmarks, metric annotations, and coaching cues on each frame.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np

from config.settings import CFG, VisualizationConfig
from core.landmark_extractor import ExtractedLandmarks
from metrics.base_metric import MetricResult, Zone


_mp_drawing = mp.solutions.drawing_utils
_mp_drawing_styles = mp.solutions.drawing_styles
_mp_pose = mp.solutions.pose


class Overlay:
    """Stateless drawer — one call per frame."""

    def __init__(self, config: Optional[VisualizationConfig] = None) -> None:
        self._cfg = config or CFG.visualization

    # ── public API ────────────────────────────────────────────────────────
    def draw(
        self,
        frame: np.ndarray,
        landmarks: Optional[ExtractedLandmarks],
        results: List[MetricResult],
    ) -> np.ndarray:
        """Return a copy of *frame* with all annotations burned in."""
        canvas = frame.copy()

        # 1. Draw MediaPipe skeleton (if we have landmarks)
        # We skip the built‑in drawing and draw our own minimal skeleton
        # to keep things clean — but you could use _mp_drawing here.
        if landmarks is not None:
            self._draw_skeleton(canvas, landmarks)

        # 2. Draw metric-specific overlays
        for result in results:
            self._draw_metric(canvas, result)

        # 4. HUD text panel (top‑left)
        self._draw_hud(canvas, results)

        return canvas

    # ── wall line ─────────────────────────────────────────────────────────
    def _draw_wall_line(self, canvas: np.ndarray) -> None:
        h, w = canvas.shape[:2]
        wall_x = int(CFG.wall.wall_x_normalized * w)
        cv2.line(canvas, (wall_x, 0), (wall_x, h), (200, 200, 200), 1, cv2.LINE_AA)

    # ── skeleton ──────────────────────────────────────────────────────────
    _SKELETON_EDGES = [
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_hip", "left_knee"),
        ("right_hip", "right_knee"),
        ("left_knee", "left_ankle"),
        ("right_knee", "right_ankle"),
        ("left_shoulder", "left_wrist"),
        ("right_shoulder", "right_wrist"),
    ]

    def _draw_skeleton(
        self, canvas: np.ndarray, lm: ExtractedLandmarks
    ) -> None:
        for a, b in self._SKELETON_EDGES:
            if a in lm.pixel and b in lm.pixel:
                pt_a = tuple(lm.pixel[a].tolist())
                pt_b = tuple(lm.pixel[b].tolist())
                cv2.line(canvas, pt_a, pt_b, (255, 255, 255), 1, cv2.LINE_AA)

        for name, pt in lm.pixel.items():
            cv2.circle(canvas, tuple(pt.tolist()), 4, (0, 255, 255), -1, cv2.LINE_AA)

    # ── metric overlay ────────────────────────────────────────────────────
    def _draw_metric(self, canvas: np.ndarray, result: MetricResult) -> None:
        color = self._zone_color(result.zone)

        # Specific overlay for Hip → Wall proximity (torso lean line)
        if "hip_mid_px" in result.details and "shoulder_mid_px" in result.details:
            hip = result.details["hip_mid_px"]
            shoulder = result.details["shoulder_mid_px"]
            pt_hip = (int(hip[0]), int(hip[1]))
            pt_shoulder = (int(shoulder[0]), int(shoulder[1]))

            # Draw the torso lean line (hip → shoulder midpoint)
            cv2.line(canvas, pt_hip, pt_shoulder, color, self._cfg.line_thickness + 1, cv2.LINE_AA)

            # Draw a vertical reference from the hip (ideal alignment)
            h = canvas.shape[0]
            vertical_top = (pt_hip[0], max(0, pt_hip[1] - 100))
            cv2.line(canvas, pt_hip, vertical_top, (200, 200, 200), 1, cv2.LINE_AA)

            # Annotate the lean angle near the hip
            lean_angle = result.details.get("lean_angle_deg", 0)
            cv2.putText(
                canvas, f"{lean_angle:.0f} deg", (pt_hip[0] + 10, pt_hip[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale * 0.7,
                color, 1, cv2.LINE_AA,
            )

            # Circles at endpoints
            cv2.circle(canvas, pt_hip, 6, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt_shoulder, 6, color, -1, cv2.LINE_AA)

    # ── HUD ──────────────────────────────────────────────────────────────
    def _draw_hud(
        self, canvas: np.ndarray, results: List[MetricResult]
    ) -> None:
        y_offset = 30
        for r in results:
            color = self._zone_color(r.zone)
            text = f"{r.name}: {r.value:.3f} [{r.zone.value}]"
            cv2.putText(
                canvas, text, (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale,
                color, 1, cv2.LINE_AA,
            )
            y_offset += 25

            # coaching cue underneath
            cv2.putText(
                canvas, f"  {r.message}", (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, self._cfg.font_scale * 0.8,
                color, 1, cv2.LINE_AA,
            )
            y_offset += 30

    # ── helpers ──────────────────────────────────────────────────────────
    def _zone_color(self, zone: Zone) -> tuple:
        return {
            Zone.GOOD: self._cfg.color_good,
            Zone.WARNING: self._cfg.color_warning,
            Zone.BAD: self._cfg.color_bad,
        }[zone]
