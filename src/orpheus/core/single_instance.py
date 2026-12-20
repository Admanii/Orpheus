"""Single-instance guard preventing duplicate slide-advancing processes."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import TracebackType

logger = logging.getLogger(__name__)

DEFAULT_MUTEX_NAME = "Local\\OrpheusSingleInstance"
_ERROR_ALREADY_EXISTS = 183


class AlreadyRunningError(RuntimeError):
    """Raised when another Orpheus instance already holds the instance lock."""


class SingleInstanceGuard:
    """Cross-platform single-instance lock (Windows named mutex / POSIX flock)."""

    def __init__(self, name: str = DEFAULT_MUTEX_NAME) -> None:
        self._name = name
        self._handle: int | None = None
        self._lock_file_fd: int | None = None
        self._lock_path: Path | None = None
        self._acquired = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> bool:
        """Attempt to acquire the single-instance lock without blocking."""
        if self._acquired:
            return True
        if sys.platform == "win32":
            return self._acquire_windows()
        return self._acquire_posix()

    def _acquire_windows(self) -> bool:
        if sys.platform != "win32":
            return False
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool

        handle = kernel32.CreateMutexW(None, False, self._name)
        last_error = ctypes.get_last_error()
        if not handle:
            logger.warning("CreateMutexW failed with error %d", last_error)
            return False
        if last_error == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False

        self._handle = int(handle)
        self._acquired = True
        return True

    def _acquire_posix(self) -> bool:
        import fcntl as _fcntl
        from typing import Any

        fcntl: Any = _fcntl
        safe_name = self._name.replace("\\", "_").replace("/", "_")
        lock_path = Path(tempfile.gettempdir()) / f"{safe_name}.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._lock_file_fd = fd
        self._lock_path = lock_path
        self._acquired = True
        return True

    def release(self) -> None:
        """Release the held lock if acquired."""
        if not self._acquired:
            return
        if sys.platform == "win32" and self._handle is not None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_bool
            kernel32.CloseHandle(self._handle)
            self._handle = None
        elif self._lock_file_fd is not None:
            import fcntl as _fcntl
            from typing import Any

            fcntl: Any = _fcntl
            try:
                fcntl.flock(self._lock_file_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_file_fd)
                self._lock_file_fd = None
        self._acquired = False

    def __enter__(self) -> SingleInstanceGuard:
        if not self.acquire():
            raise AlreadyRunningError("Another Orpheus instance is already running.")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()
