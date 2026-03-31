"""
Climb AI — Configuration & Thresholds
======================================
Central place for every tuneable knob.  Import as:

    from config.settings import CFG
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


# ─── MediaPipe Pose parameters ───────────────────────────────────────────────
@dataclass
class MediaPipeConfig:
    """Mirrors the kwargs accepted by mp.solutions.pose.Pose."""
    static_image_mode: bool = False
    model_complexity: int = 1          # 0 = lite, 1 = full, 2 = heavy
    smooth_landmarks: bool = True
    enable_segmentation: bool = False
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


# ─── Wall‑reference calibration ──────────────────────────────────────────────
@dataclass
class WallCalibrationConfig:
    """
    How we determine where the wall surface is in the frame.

    * ``wall_x_normalized``  - default vertical line at 95 % of frame width
      (i.e. climbing wall assumed to be on the right side of the camera).
    * ``reference_side``     - "right" or "left"; which side of the frame is
      the wall.
    """
    wall_x_normalized: float = 0.95
    reference_side: str = "right"       # "left" | "right"


# ─── Hip → Wall metric thresholds ────────────────────────────────────────────
@dataclass
class HipWallThresholds:
    """
    Proximity score thresholds (0 = far, 1 = on the wall).

    * ``good``    - proximity ≥ 0.65  → green zone (hips close)
    * ``warning`` - proximity ≥ 0.35  → yellow zone (drifting)
    * anything below ``warning``      → red zone (hips far)
    """
    good: float = 0.65
    warning: float = 0.35


# ─── Visualisation defaults ──────────────────────────────────────────────────
@dataclass
class VisualizationConfig:
    color_good: Tuple[int, int, int] = (0, 255, 0)        # BGR green
    color_warning: Tuple[int, int, int] = (0, 200, 255)   # BGR yellow‑ish
    color_bad: Tuple[int, int, int] = (0, 0, 255)         # BGR red
    line_thickness: int = 2
    font_scale: float = 0.6
    overlay_alpha: float = 0.35


# ─── Pipeline / general ─────────────────────────────────────────────────────
@dataclass
class PipelineConfig:
    """Top-level knobs that affect the analysis pipeline."""
    input_source: str = "0"              # webcam index or path to video file
    output_path: str = "output.mp4"
    show_preview: bool = True
    log_csv: bool = True
    csv_path: str = "metrics_log.csv"
    fps_target: int = 30


# ─── Aggregate configuration object ─────────────────────────────────────────
@dataclass
class AppConfig:
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    wall: WallCalibrationConfig = field(default_factory=WallCalibrationConfig)
    hip_wall: HipWallThresholds = field(default_factory=HipWallThresholds)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


# Singleton‑style default — just ``from config.settings import CFG``
CFG = AppConfig()
