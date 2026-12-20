"""Immutable domain events emitted across SnapSlide components."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class EngineState(StrEnum):
    """High-level runtime state of the SnapSlide state machine."""

    DISARMED = "disarmed"
    ARMED = "armed"
    CALIBRATING = "calibrating"
    COOLDOWN = "cooldown"
    PENDING_DOUBLE = "pending_double"
    FAULT = "fault"


class SlideAction(StrEnum):
    """Slide navigation command."""

    NEXT = "next"
    PREVIOUS = "previous"


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    """Diagnostic metrics accompanying a snap detection candidate."""

    snr_db: float
    onset_ratio: float
    crest_factor: float
    hf_lf_ratio: float
    decay_ms: float | None
    peak_abs: float
    clipped: bool


@dataclass(frozen=True, slots=True)
class SnapDetected:
    """Emitted when the detector accepts a finger-snap transient."""

    timestamp_ns: int
    confidence: float
    metrics: DetectionMetrics


@dataclass(frozen=True, slots=True)
class VoiceCommandDetected:
    """Emitted when the voice recognizer spots a configured slide command."""

    timestamp_ns: int
    phrase: str
    action: SlideAction
    confidence: float | None = None
    is_partial: bool = False


@dataclass(frozen=True, slots=True)
class StateChanged:
    """Emitted whenever the engine state machine transitions."""

    timestamp_ns: int
    previous: EngineState
    current: EngineState
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ActionTriggered:
    """Emitted when a gesture resolves to a slide navigation action."""

    timestamp_ns: int
    action: SlideAction
    executed: bool
    latency_ms: float | None = None
    backend: str = ""
    suppressed_reason: str = ""


@dataclass(frozen=True, slots=True)
class FaultOccurred:
    """Emitted on recoverable or fatal subsystem faults."""

    timestamp_ns: int
    component: str
    message: str
    recoverable: bool = True


@dataclass(frozen=True, slots=True)
class NotificationEvent:
    """User-facing informational notice (e.g., hotkey conflict, config reset)."""

    timestamp_ns: int
    level: str
    title: str
    message: str


AppEvent = (
    SnapDetected
    | VoiceCommandDetected
    | StateChanged
    | ActionTriggered
    | FaultOccurred
    | NotificationEvent
)
