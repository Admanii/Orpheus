# Orpheus (SnapSlide)

A Windows-first, **100% offline** hands-free slide controller that lets you advance and go back in presentations (PowerPoint, Google Slides, Canva, PDF viewers) using **finger snaps**, **voice commands (`"next"` / `"back"`)**, or **both at once (`hybrid`, default)**.

*Python package, CLI, and executable name: `snapslide` / `SnapSlide.exe`.*

[![CI](https://github.com/Admanii/Orpheus/actions/workflows/ci.yml/badge.svg)](https://github.com/Admanii/Orpheus/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

- **Hybrid control by default:** Use finger snaps, voice commands, or both seamlessly from the same microphone stream.
- **Offline voice commands (`"next"` / `"back"`):** Grammar-constrained streaming recognition powered by [Vosk](https://alphacephei.com/vosk/), running on a dedicated background thread with silence RMS gating and exact-utterance matching to avoid accidental mid-sentence triggers.
- **Low-latency DSP snap detection (`< 25 ms` P95 in single-snap mode):** Stateful Butterworth bandpass (`1.8–7.5 kHz`) + low-band reference (`100–800 Hz`) with adaptive noise floor, onset sharpness, crest factor, HF/LF energy ratio, decay envelope gate, and clipping rejection.
- **Native sample-rate negotiation:** Never hardcodes `44,100 Hz` — queries WASAPI/PortAudio native rates (e.g., `48,000 Hz`) and resamples internally to `16 kHz` PCM for voice recognition.
- **Lock-free real-time capture:** Pre-allocated SPSC ring buffer; the audio callback performs zero locks, allocations, or I/O.
- **Live-talk safety & UX:** Single-instance mutex guard, global pause/resume hotkey (`ctrl+alt+s`), system tray icon with color-coded state and startup notification, optional click-through status dot overlay, foreground window allowlist, and automatic microphone disconnect/reconnect recovery.
- **Universal + PowerPoint COM output:** Win32 `SendInput` arrow keys (hardware scan-code safe, with `pynput` fallback), plus optional `pywin32` PowerPoint COM adapter (`[powerpoint]`).
- **Privacy-first:** 100% local processing, zero outbound network calls at runtime, and raw audio is never saved to disk unless you explicitly run `snapslide record`.

## Quick Start

### Option 1: Portable Windows App (No Setup Required)

1. Download `SnapSlide-<version>-win64.zip` from the [**Releases** page](https://github.com/Admanii/Orpheus/releases/latest) (or build it locally — see [Packaging](#packaging-windows-portable-bundle)).
2. Extract the `.zip` anywhere.
3. Double-click **`SnapSlide.exe`**.

The portable bundle includes Python, PortAudio, `pywin32`, `vosk`, and the offline English Vosk speech model — no Python installation or extra downloads required. It starts in **`hybrid`** mode directly in your system tray (check the `^` overflow menu near the clock).

> **SmartScreen note:** Un-signed PyInstaller builds may trigger *"Windows protected your PC"* on first launch. Click **More info → Run anyway**.

### Option 2: Run from Source

Requires **Python 3.11+**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Optional extras:

```powershell
pip install -e ".[voice]"        # Offline Vosk voice commands ("next" / "back")
pip install -e ".[powerpoint]"   # PowerPoint COM backend (Windows)
pip install -e ".[vision]"       # Optional MediaPipe hand-gesture gate
```

If using voice mode from source, download the ~40 MB offline English Vosk model once (the only network call SnapSlide ever makes):

```powershell
snapslide voice-setup
```

## Usage

### System Tray App

```powershell
snapslide-tray   # Launches windowless in the system tray (or: snapslide tray)
```

Right-click the tray icon to switch **Input Mode** (`Snaps Only`, `Voice Commands (Next/Back)`, `Hybrid (Snaps + Voice)`), **Gesture Mode** (`Single Snap` or `Single + Double`), **Output Backend**, **Sensitivity**, **Microphone**, or **Status Dot Overlay**.

### CLI Commands

| Command | Description |
|---|---|
| `snapslide devices` | List available input microphones and native sample rates |
| `snapslide diagnose` | Inspect Python, config, voice model readiness, and mic negotiation |
| `snapslide calibrate` | 3-step room calibration for snap detection (writes `config.toml`) |
| `snapslide voice-setup` | Opt-in download of the offline Vosk English speech model |
| `snapslide run` | Run headless CLI listener (default: `hybrid` mode, `keyboard` backend) |
| `snapslide tray` | Launch the system tray app attached to the console |
| `snapslide record <file.wav>` | Opt-in WAV clip recording (`--duration` seconds) |
| `snapslide eval <fixtures_dir>` | Evaluate the DSP detector against a `manifest.json` fixture folder |

Common `snapslide run` flags:

```powershell
# Safe dry-run (logs detections without sending keypresses)
snapslide run --dry-run --verbose

# Voice commands only ("next" / "back")
snapslide run --input-mode voice

# Snaps only, with double-snap for Previous slide (+~380 ms delay on Next)
snapslide run --input-mode snap --mode single_and_double

# Direct PowerPoint COM control (falls back to keyboard arrow keys)
snapslide run --backend powerpoint_com

# Select a specific microphone by index or name substring
snapslide run --device 1
```

Press **`Ctrl+Alt+S`** at any time to pause/resume listening (useful during Q&A).

### Offline Evaluation & Fixture Generation

```powershell
python scripts/generate_fixtures.py
snapslide eval tests/fixtures
```

## Configuration & Logs

- **Config:** `%APPDATA%\snapslide\config.toml` (atomic writes, schema-versioned, auto-backups corrupt files).
- **Logs:** `%APPDATA%\snapslide\logs\snapslide.log` (rotating `5 MB × 3` backups).
- **Voice model cache (source installs):** `%APPDATA%\snapslide\models\vosk-model-small-en-us-0.15` (bundled automatically inside `SnapSlide.exe`).

Example `config.toml` snippet:

```toml
[control]
input_mode = "hybrid"          # "snap" | "voice" | "hybrid"
gesture_mode = "single_only"   # "single_only" | "single_and_double"
output_backend = "keyboard"    # "keyboard" | "powerpoint_com" | "dry_run"
foreground_allowlist = []      # e.g. ["PowerPoint", "Google Slides"]

[voice]
next_phrases = ["next"]
previous_phrases = ["back"]
require_exact_phrase = true    # Prevents accidental triggers mid-sentence
cooldown_ms = 1200.0
```

## Packaging (Windows Portable Bundle)

```powershell
pip install -e ".[dev,powerpoint,voice]"
snapslide voice-setup
python scripts/build_icon.py
pyinstaller --noconfirm packaging/snapslide.spec
# Output: dist\SnapSlide\SnapSlide.exe
```

## Live-Talk Hardware QA Checklist

Run these checks on your presentation laptop before going on stage:

- [ ] `snapslide devices` detects your intended microphone at its native rate.
- [ ] `snapslide calibrate` run in the actual talk room (or with the same laptop/lapel mic) if using snaps.
- [ ] `python scripts/live_qa.py`: snap 20 times at 1 m, 2 m, and 3 m → verify ≥ 95% recall.
- [ ] Test voice commands `"next"` and `"back"` with a short pause, and confirm normal sentences don't false-trigger.
- [ ] 10-minute false-positive soak test: talk normally, type, tap the desk, play applause audio.
- [ ] Test against **PowerPoint fullscreen**, **PowerPoint Presenter View**, **Google Slides**, and a **PDF viewer**.
- [ ] Test global hotkey (`ctrl+alt+s`) pauses and resumes cleanly for Q&A.
- [ ] Confirm launching a second instance does not double-advance slides.
- [ ] Unplug/reconnect USB or Bluetooth mic and verify auto-recovery from `FAULT` (red tray icon → green).
- [ ] Test Windows Sleep/Resume while armed.

## Troubleshooting

- **Snaps rejected as `gate=clipped` (`peak=1.000`):** Your mic input gain is too hot. Lower it in **Windows Settings → System → Sound → Input** (e.g., 50–70%) so snaps peak below `1.0`, then re-run `snapslide calibrate`.
- **No microphone / permission denied:** Check **Windows Settings → Privacy & security → Microphone** and allow desktop apps to access the mic.
- **Keys not received by an elevated window (UIPI):** SnapSlide runs without Administrator rights by design. Windows blocks `SendInput` from normal-privilege apps into elevated windows; run your presentation app at standard user level.
- **Too many false triggers in a noisy room:** Switch tray **Sensitivity** to **Low**, re-run `snapslide calibrate`, keep `require_exact_phrase = true` for voice, configure `foreground_allowlist`, or use a lapel mic.
- **Tray app appears to exit immediately from PowerShell:** `snapslide-tray` and `SnapSlide.exe` are windowless GUI apps; check the system tray (`^` overflow menu near the clock). Use `snapslide tray` to see console output.

## Development

```powershell
ruff check .
ruff format --check .
mypy
pytest --cov=snapslide --cov-report=term-missing
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [SECURITY.md](SECURITY.md) for privacy and security details.

## Author

**Muhammad Ahmed** — [GitHub](https://github.com/Admanii) · [LinkedIn](https://www.linkedin.com/in/muhammad-ahmed-fau/)

## License

[MIT](LICENSE)
