"""
Climb AI — Geometry Helpers
============================
Shared math utilities used by metrics and other modules.
"""

from __future__ import annotations

import numpy as np


def euclidean_2d(a: np.ndarray, b: np.ndarray) -> float:
    """2-D Euclidean distance (ignores z if present)."""
    d = a[:2] - b[:2]
    return float(np.linalg.norm(d))


def euclidean_3d(a: np.ndarray, b: np.ndarray) -> float:
    """3-D Euclidean distance."""
    return float(np.linalg.norm(a[:3] - b[:3]))


def angle_between(
    a: np.ndarray,
    vertex: np.ndarray,
    b: np.ndarray,
) -> float:
    """
    Angle at *vertex* formed by segments vertex→a and vertex→b.

    Returns degrees in [0, 180].
    """
    va = a[:2] - vertex[:2]
    vb = b[:2] - vertex[:2]
    cos_theta = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def normalize_to_frame(
    px_x: int,
    px_y: int,
    frame_w: int,
    frame_h: int,
) -> tuple[float, float]:
    """Convert pixel coordinates → 0-1 normalised."""
    return px_x / frame_w, px_y / frame_h


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise midpoint."""
    return (a + b) / 2.0
