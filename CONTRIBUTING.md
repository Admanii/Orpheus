# Contributing to SnapSlide

Thanks for your interest in contributing to SnapSlide!

## Local Setup

Requires **Python 3.11+**. Windows is the primary target for audio capture, Win32 `SendInput`, PowerPoint COM, and system tray features; core DSP, state machine, and voice matching modules are cross-platform and tested on Linux in CI.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Optional extras:
```powershell
pip install -e ".[powerpoint]"   # PowerPoint COM backend (Windows)
pip install -e ".[voice]"        # Offline Vosk voice command recognition
pip install -e ".[vision]"       # Optional MediaPipe hand-gesture gate
```

To test voice commands locally:
```powershell
snapslide voice-setup
```

## Before Opening a Pull Request

Run all checks locally and make sure they pass:

```powershell
ruff check .
ruff format --check .
mypy
python scripts/generate_fixtures.py
pytest --cov=snapslide --cov-report=term-missing
```

## Guidelines

- **Real-time safety:** Never add locks, allocations, disk I/O, or blocking calls inside the PortAudio capture callback.
- **Privacy first:** Keep runtime audio/voice processing 100% local with zero outbound network calls (model downloads must stay strictly opt-in).
- **Keep tests deterministic:** Use `FakeClock` and injected fakes/streams instead of sleeping on real microphones or wall-clock time.
- **Never commit** `.venv/`, `dist/`, `build/`, `*.zip`, downloaded Vosk models, `*.log`, or personal audio recordings.
- Keep pull requests focused and include unit or integration tests for behavioral changes.

## Building the Windows Bundle

```powershell
pip install -e ".[dev,powerpoint,voice]"
snapslide voice-setup
python scripts/build_icon.py
pyinstaller --noconfirm packaging/snapslide.spec
```
