"""Unit tests for the single-instance lock guard."""

from __future__ import annotations

import uuid

import pytest

from snapslide.core.single_instance import AlreadyRunningError, SingleInstanceGuard


def test_single_instance_prevents_double_acquire() -> None:
    name = f"Local\\SnapSlideTest_{uuid.uuid4().hex}"
    first = SingleInstanceGuard(name)
    second = SingleInstanceGuard(name)
    try:
        assert first.acquire() is True
        assert first.acquire() is True  # idempotent
        assert second.acquire() is False
        first.release()
        assert second.acquire() is True
    finally:
        first.release()
        second.release()


def test_single_instance_context_manager_raises() -> None:
    name = f"Local\\SnapSlideTest_{uuid.uuid4().hex}"
    with SingleInstanceGuard(name), pytest.raises(AlreadyRunningError), SingleInstanceGuard(name):
        pass
