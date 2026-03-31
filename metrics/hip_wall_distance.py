"""
Climb AI — Hip ↔ Wall Proximity Metric
========================================
Estimates how close the climber's hips are to the wall using two
complementary approaches that work from ANY camera angle:

1. **Torso lean angle** — angle between the hip->shoulder vector and
   true vertical.  When hips are pressed to the wall the torso stays
   roughly upright (small angle); when hips sag away the torso tilts
   forward (large angle).

2. **Shoulder-width ratio** — apparent shoulder width in pixels,
   normalised to frame width.  As the climber presses into the wall
   their shoulders appear narrower (foreshortening).  This serves as a
   secondary depth cue.

The two signals are fused into a single 0-1 **proximity score**
(1 = hips on the wall, 0 = hips far away).

**Why it matters**
Keeping hips close to the wall shifts the centre of gravity over the
feet, reduces arm fatigue, and enables smoother weight transfers.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from config.settings import CFG, HipWallThresholds
from core.landmark_extractor import ExtractedLandmarks
from metrics.base_metric import BaseMetric, MetricResult, Zone
from utils.geometry import angle_between, euclidean_2d


class HipWallDistance(BaseMetric):
    """Hip-to-wall proximity via torso lean + shoulder-width proxy."""

    def __init__(
        self,
        wall_cfg=None,          # kept for backward compat, ignored now
        thresholds: Optional[HipWallThresholds] = None,
        min_visibility: float = 0.5,
        lean_weight: float = 0.7,
        width_weight: float = 0.3,
    ) -> None:
        self._thresh = thresholds or CFG.hip_wall
        self._min_vis = min_visibility
        # Fusion weights (must sum to 1)
        self._w_lean = lean_weight
        self._w_width = width_weight

    # ── BaseMetric interface ──────────────────────────────────────────────
    @property
    def name(self) -> str:
        return "Hip -> Wall proximity"

    def compute(self, landmarks: ExtractedLandmarks) -> Optional[MetricResult]:
        required = ["left_hip", "right_hip", "left_shoulder", "right_shoulder"]
        if any(landmarks.visibility.get(k, 0) < self._min_vis for k in required):
            return None

        # ── 1. Torso lean angle ──────────────────────────────────────────
        hip_mid = (
            landmarks.normalized["left_hip"][:2]
            + landmarks.normalized["right_hip"][:2]
        ) / 2.0
        shoulder_mid = (
            landmarks.normalized["left_shoulder"][:2]
            + landmarks.normalized["right_shoulder"][:2]
        ) / 2.0

        # Vector from hip midpoint UP to shoulder midpoint
        torso_vec = shoulder_mid - hip_mid  # (dx, dy) — note: y increases downward

        # True vertical in image coords points downward: (0, 1)
        # We want the angle between torso and vertical
        # Since torso_vec points upward (negative dy), we compare with (0, -1)
        vertical = np.array([0.0, -1.0])
        cos_angle = np.dot(torso_vec, vertical) / (
            np.linalg.norm(torso_vec) * np.linalg.norm(vertical) + 1e-8
        )
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        lean_angle_deg = float(np.degrees(np.arccos(cos_angle)))

        # Map lean angle to 0‑1 score (0° → 1.0 best, ≥45° → 0.0 worst)
        lean_score = float(np.clip(1.0 - lean_angle_deg / 45.0, 0.0, 1.0))

        # ── 2. Shoulder‑width ratio ──────────────────────────────────────
        shoulder_dist = euclidean_2d(
            landmarks.normalized["left_shoulder"],
            landmarks.normalized["right_shoulder"],
        )
        # Typical frontal shoulder width is ~0.25‑0.35 normalised.
        # Side view (hips on wall) compresses this to ~0.05‑0.12.
        # Map: ≤0.10 → 1.0 (close to wall), ≥0.30 → 0.0 (facing camera)
        width_score = float(np.clip(1.0 - (shoulder_dist - 0.10) / 0.20, 0.0, 1.0))

        # ── 3. Fused proximity score ─────────────────────────────────────
        proximity = self._w_lean * lean_score + self._w_width * width_score
        proximity = round(float(np.clip(proximity, 0.0, 1.0)), 4)

        # Classify — note: thresholds now refer to the *proximity* score
        # (higher = better, opposite of the old "distance" interpretation)
        zone, message = self._classify(proximity)

        # Pixel coords for the overlay
        hip_mid_px = (
            (landmarks.pixel["left_hip"] + landmarks.pixel["right_hip"]) // 2
        )
        shoulder_mid_px = (
            (landmarks.pixel["left_shoulder"] + landmarks.pixel["right_shoulder"]) // 2
        )

        return MetricResult(
            name=self.name,
            value=proximity,
            zone=zone,
            message=message,
            details={
                "lean_angle_deg": round(lean_angle_deg, 1),
                "lean_score": round(lean_score, 4),
                "shoulder_width_norm": round(shoulder_dist, 4),
                "width_score": round(width_score, 4),
                "hip_mid_px": hip_mid_px.tolist(),
                "shoulder_mid_px": shoulder_mid_px.tolist(),
            },
        )

    # ── internal ──────────────────────────────────────────────────────────
    def _classify(self, proximity: float) -> tuple[Zone, str]:
        """Classify based on proximity score (1 = best, 0 = worst)."""
        if proximity >= 0.65:
            return Zone.GOOD, "Hips tight to the wall — nice!"
        elif proximity >= 0.35:
            return Zone.WARNING, "Hips drifting — press them closer."
        else:
            return Zone.BAD, "Hips far from wall — re-engage your core!"
