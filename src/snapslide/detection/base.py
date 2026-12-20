"""Detector protocol and structured detection result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from snapslide.core.events import DetectionMetrics


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Outcome for a single evaluated transient candidate."""

    timestamp_ns: int
    accepted: bool
    confidence: float
    metrics: DetectionMetrics
    failed_gate: str = ""
    latency_ms: float = 0.0


class SnapDetector(Protocol):
    """Streaming snap detector interface."""

    def process_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int,
        *,
        include_rejected: bool = False,
    ) -> list[DetectionResult]:
        """Process contiguous mono float32 audio samples and return detections."""
        ...

    def reset(self) -> None:
        """Reset filter and adaptive state."""
        ...
