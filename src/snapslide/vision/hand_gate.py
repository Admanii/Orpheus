"""Optional MediaPipe Hands verifier for hybrid audio+vision gating (`[vision]`)."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

_THUMB_TIP = 4
_MIDDLE_TIP = 12
_WRIST = 0
_MIDDLE_MCP = 9


class MediaPipeHandGate:
    """Tracks thumb-to-middle-finger motion as an optional hybrid gate.

    Requires optional dependencies: `pip install snapslide[vision]`.
    """

    def __init__(
        self,
        *,
        camera_index: int = 0,
        window_ms: float = 250.0,
        velocity_threshold: float = 0.08,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._camera_index = camera_index
        self._window_ns = round(window_ms * 1_000_000)
        self._velocity_threshold = velocity_threshold
        self._clock_ns = clock_ns
        self._last_motion_ns = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def allows(self, timestamp_ns: int) -> bool:
        """Return True if a rapid thumb/middle-finger gesture occurred recently."""
        return (timestamp_ns - self._last_motion_ns) <= self._window_ns

    def start(self) -> bool:
        """Start background webcam tracking thread. Returns False if extras missing."""
        try:
            import cv2  # noqa: F401
            import mediapipe  # noqa: F401
        except ImportError:
            logger.warning("Vision extras not installed; run `pip install snapslide[vision]`.")
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="snapslide-vision", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            logger.warning("Could not open webcam index %d for vision gate.", self._camera_index)
            return
        hands = mp.solutions.hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        prev_dist: float | None = None
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    for lm_list in res.multi_hand_landmarks:
                        lm = lm_list.landmark
                        hand_scale = math.hypot(
                            lm[_MIDDLE_MCP].x - lm[_WRIST].x,
                            lm[_MIDDLE_MCP].y - lm[_WRIST].y,
                        )
                        if hand_scale <= 1e-4:
                            continue
                        dist = (
                            math.hypot(
                                lm[_THUMB_TIP].x - lm[_MIDDLE_TIP].x,
                                lm[_THUMB_TIP].y - lm[_MIDDLE_TIP].y,
                            )
                            / hand_scale
                        )
                        if (
                            prev_dist is not None
                            and abs(dist - prev_dist) >= self._velocity_threshold
                        ):
                            self._last_motion_ns = self._clock_ns()
                        prev_dist = dist
        finally:
            hands.close()
            cap.release()
