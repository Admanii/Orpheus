"""Real-time `sounddevice` input capture backed by an SPSC ring buffer."""

from __future__ import annotations

import logging
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt
import sounddevice as sd

from snapslide.audio.device import (
    AudioDeviceError,
    StreamParams,
    negotiate_stream_params,
    resolve_input_device,
)
from snapslide.audio.ring_buffer import SPSCRingBuffer

logger = logging.getLogger(__name__)


class AudioCaptureStream:
    """Non-blocking mono float32 microphone stream.

    The PortAudio callback performs zero allocations, zero locks, and zero I/O:
    it copies incoming samples straight into a pre-allocated `SPSCRingBuffer`.
    """

    def __init__(
        self,
        *,
        device_selector: str | int | None = None,
        target_block_ms: float = 8.0,
        ring_buffer_seconds: float = 4.0,
        preferred_sample_rate: int | None = None,
        params: StreamParams | None = None,
    ) -> None:
        if params is None:
            dev = resolve_input_device(device_selector)
            params = negotiate_stream_params(
                dev,
                target_block_ms=target_block_ms,
                preferred_sample_rate=preferred_sample_rate,
            )
        self._params = params
        capacity = max(params.block_size * 8, round(params.sample_rate * ring_buffer_seconds))
        self._ring_buffer = SPSCRingBuffer(capacity)
        self._stream: sd.InputStream | None = None
        self._overflow_count = 0
        self._stream_error_count = 0
        self._last_status_flag = ""

    @property
    def params(self) -> StreamParams:
        return self._params

    @property
    def sample_rate(self) -> int:
        return self._params.sample_rate

    @property
    def block_size(self) -> int:
        return self._params.block_size

    @property
    def ring_buffer(self) -> SPSCRingBuffer:
        return self._ring_buffer

    @property
    def overflow_count(self) -> int:
        return self._overflow_count

    @property
    def stream_error_count(self) -> int:
        return self._stream_error_count

    @property
    def dropped_frames(self) -> int:
        return self._ring_buffer.dropped_frames

    @property
    def last_status_flag(self) -> str:
        return self._last_status_flag

    @property
    def is_active(self) -> bool:
        if self._stream is None:
            return False
        try:
            return bool(self._stream.active)
        except Exception:
            return False

    def _callback(
        self,
        indata: npt.NDArray[np.float32],
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info
        if status:
            if status.input_overflow:
                self._overflow_count += 1
            else:
                self._stream_error_count += 1
            self._last_status_flag = str(status)
        # `indata[:, 0]` is a 1-D float32 view (no copy/allocation).
        self._ring_buffer.write(indata[:, 0])

    def start(self) -> None:
        """Open and start the real-time input stream."""
        if self._stream is not None:
            return
        try:
            stream = sd.InputStream(
                device=self._params.device.index,
                channels=1,
                samplerate=self._params.sample_rate,
                blocksize=self._params.block_size,
                dtype="float32",
                latency="low",
                callback=self._callback,
            )
            stream.start()
            self._stream = stream
        except Exception as exc:
            raise AudioDeviceError(
                f"Failed to open microphone '{self._params.device.name}' "
                f"at {self._params.sample_rate} Hz: {exc}"
            ) from exc
        logger.info(
            "Audio stream started: device='%s' rate=%d Hz block=%d frames",
            self._params.device.name,
            self._params.sample_rate,
            self._params.block_size,
        )

    def read(self, max_frames: int | None = None) -> npt.NDArray[np.float32]:
        """Read available frames from the ring buffer."""
        limit = self._ring_buffer.available_read() if max_frames is None else max_frames
        return self._ring_buffer.read(limit)

    def stop(self) -> None:
        """Stop and close the underlying audio stream safely."""
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception as exc:
            logger.debug("Error stopping audio stream: %s", exc)
        try:
            stream.close()
        except Exception as exc:
            logger.debug("Error closing audio stream: %s", exc)
        logger.info("Audio stream closed.")

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> AudioCaptureStream:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
