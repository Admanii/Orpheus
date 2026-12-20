"""Voice recognizer protocol, result types, and error definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from snapslide.core.events import SlideAction


class VoiceModelError(RuntimeError):
    """Raised when the offline speech recognizer or its model cannot be loaded."""


@dataclass(frozen=True, slots=True)
class VoiceCommandResult:
    """A recognized voice command emitted by a `VoiceRecognizer`."""

    timestamp_ns: int
    phrase: str
    action: SlideAction
    confidence: float | None = None
    is_partial: bool = False


class VoiceRecognizer(Protocol):
    """Streaming offline voice command recognizer interface."""

    def process_chunk(
        self,
        chunk: npt.NDArray[np.float32],
        sample_rate: int,
        timestamp_ns: int,
    ) -> list[VoiceCommandResult]:
        """Process contiguous mono float32 audio samples and return spotted commands."""
        ...

    def reset(self) -> None:
        """Reset streaming recognizer and resampler state."""
        ...

    def close(self) -> None:
        """Release underlying model resources."""
        ...
