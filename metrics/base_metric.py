"""
Climb AI — Base Metric
=======================
Every analysis metric inherits from :class:`BaseMetric` so the pipeline
can treat them uniformly (strategy pattern).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from core.landmark_extractor import ExtractedLandmarks


class Zone(Enum):
    """Traffic-light feedback zone."""
    GOOD = "good"
    WARNING = "warning"
    BAD = "bad"


@dataclass
class MetricResult:
    """
    Standardised output every metric must return.

    Attributes
    ----------
    name : str
        Human-readable metric name (e.g. ``"Hip → Wall distance"``).
    value : float
        The raw numeric measurement.
    zone : Zone
        Colour-coded feedback zone.
    message : str
        Short coaching cue shown to the climber.
    details : dict
        Anything extra the visualiser or logger might need.
    """
    name: str
    value: float
    zone: Zone
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


class BaseMetric(ABC):
    """Interface that every metric plug-in must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return a short, display-friendly name."""
        ...

    @abstractmethod
    def compute(self, landmarks: ExtractedLandmarks) -> Optional[MetricResult]:
        """
        Compute the metric from extracted landmarks.

        Returns *None* when the required landmarks are not visible enough
        to produce a reliable measurement.
        """
        ...
