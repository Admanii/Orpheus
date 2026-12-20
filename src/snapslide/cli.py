"""Full CLI for SnapSlide: run, tray, calibrate, record, eval, devices, diagnose."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from snapslide import __version__
from snapslide.audio.calibration import compute_calibration
from snapslide.audio.capture import AudioCaptureStream
from snapslide.audio.device import (
    AudioDeviceError,
    list_input_devices,
    negotiate_stream_params,
    resolve_input_device,
)
from snapslide.core.config import (
    GestureMode,
    InputMode,
    OutputBackend,
    get_default_config_path,
    load_config,
    save_config,
)
from snapslide.core.engine import SnapSlideEngine
from snapslide.core.events import (
    ActionTriggered,
    AppEvent,
    FaultOccurred,
    SnapDetected,
    StateChanged,
    VoiceCommandDetected,
)
from snapslide.core.logging_setup import configure_logging
from snapslide.core.single_instance import AlreadyRunningError, SingleInstanceGuard
from snapslide.detection.eval_metrics import evaluate_manifest
from snapslide.ui.hotkeys import GlobalHotkeyManager
from snapslide.voice.model_manager import (
    download_vosk_model,
    is_vosk_installed,
    resolve_model_path,
)

logger = logging.getLogger(__name__)


def _record_seconds(stream: AudioCaptureStream, duration_s: float) -> npt.NDArray[np.float32]:
    target_frames = round(duration_s * stream.sample_rate)
    chunks: list[npt.NDArray[np.float32]] = []
    collected = 0
    deadline = time.monotonic() + duration_s + 2.0
    while collected < target_frames and time.monotonic() < deadline:
        chunk = stream.read(target_frames - collected)
        if chunk.size > 0:
            chunks.append(chunk)
            collected += chunk.shape[0]
        else:
            time.sleep(0.01)
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks)[:target_frames]


def _write_wav(path: Path, samples: npt.NDArray[np.float32], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _cmd_devices(_args: argparse.Namespace) -> int:
    try:
        devices = list_input_devices()
    except AudioDeviceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not devices:
        print("No input microphone devices found.")
        return 1
    print("Available input devices:")
    for dev in devices:
        marker = " *default*" if dev.is_default_input else ""
        print(
            f"  [{dev.index}] {dev.name} | {dev.default_samplerate} Hz | "
            f"{dev.max_input_channels} ch | {dev.hostapi_name}{marker}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    configure_logging(level="DEBUG" if args.verbose else "INFO")
    cfg_path = Path(args.config) if args.config else None
    cfg, warning = load_config(cfg_path)
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)

    updates_audio: dict[str, object] = {}
    if args.device is not None:
        updates_audio["device"] = int(args.device) if args.device.isdigit() else args.device
    if updates_audio:
        cfg = cfg.model_copy(update={"audio": cfg.audio.model_copy(update=updates_audio)})

    updates_control: dict[str, object] = {}
    if args.dry_run:
        updates_control["output_backend"] = OutputBackend.DRY_RUN
    elif args.backend:
        updates_control["output_backend"] = OutputBackend(args.backend)
    if args.input_mode:
        updates_control["input_mode"] = InputMode(args.input_mode)
    if args.mode:
        updates_control["gesture_mode"] = GestureMode(args.mode)
    if updates_control:
        cfg = cfg.model_copy(update={"control": cfg.control.model_copy(update=updates_control)})
    if args.voice_model:
        cfg = cfg.model_copy(
            update={"voice": cfg.voice.model_copy(update={"model_path": args.voice_model})}
        )

    guard = SingleInstanceGuard()
    try:
        with guard:
            engine = SnapSlideEngine(cfg, include_rejected_logs=bool(args.verbose))

            def _print_event(ev: AppEvent) -> None:
                if isinstance(ev, SnapDetected):
                    print(
                        f"[SNAP] conf={ev.confidence:.2f} snr={ev.metrics.snr_db:.1f}dB "
                        f"crest={ev.metrics.crest_factor:.2f} hf/lf={ev.metrics.hf_lf_ratio:.1f} "
                        f"decay={ev.metrics.decay_ms}ms"
                    )
                elif isinstance(ev, VoiceCommandDetected):
                    conf = f"{ev.confidence:.2f}" if ev.confidence is not None else "n/a"
                    tag = " partial" if ev.is_partial else ""
                    print(f'[VOICE] "{ev.phrase}" -> {ev.action.value.upper()} conf={conf}{tag}')
                elif isinstance(ev, ActionTriggered):
                    lat = f"{ev.latency_ms:.1f}ms" if ev.latency_ms is not None else "n/a"
                    status = "OK" if ev.executed else f"SKIP({ev.suppressed_reason})"
                    print(f"[ACTION] {ev.action.value.upper()} [{ev.backend}] {status} lat={lat}")
                elif isinstance(ev, StateChanged):
                    print(f"[STATE] {ev.previous.value} -> {ev.current.value} ({ev.reason})")
                elif isinstance(ev, FaultOccurred):
                    print(f"[FAULT] {ev.component}: {ev.message}", file=sys.stderr)

            engine.add_listener(_print_event)
            hotkeys = GlobalHotkeyManager(cfg.ui.toggle_hotkey, engine.toggle_armed)
            engine.start()
            hotkey_ok = hotkeys.start()

            print(
                f"SnapSlide {__version__} running | input={cfg.control.input_mode.value} "
                f"| backend={cfg.control.output_backend.value} "
                f"| mode={cfg.control.gesture_mode.value} "
                f"| hotkey={cfg.ui.toggle_hotkey} ({'active' if hotkey_ok else 'unavailable'})"
            )
            print("Press Ctrl+C to stop.")

            stop = False

            def _handle_sig(_sig: int, _frame: object) -> None:
                nonlocal stop
                stop = True

            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_sig)

            try:
                while not stop:
                    time.sleep(0.1)
            finally:
                hotkeys.stop()
                engine.stop()
            return 0
    except AlreadyRunningError:
        print("Another SnapSlide instance is already running.", file=sys.stderr)
        return 1


def _cmd_tray(_args: argparse.Namespace) -> int:
    from snapslide.ui.tray import main as tray_main

    return tray_main()


def _cmd_calibrate(args: argparse.Namespace) -> int:
    configure_logging(level="INFO", enable_console=False)
    cfg_path = Path(args.config) if args.config else get_default_config_path()
    cfg, warning = load_config(cfg_path)
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)

    device_sel = (
        (int(args.device) if args.device.isdigit() else args.device)
        if args.device is not None
        else cfg.audio.device
    )
    try:
        stream = AudioCaptureStream(
            device_selector=device_sel,
            target_block_ms=cfg.audio.target_block_ms,
            ring_buffer_seconds=6.0,
            preferred_sample_rate=cfg.audio.preferred_sample_rate,
        )
        with stream:
            print(f"Calibrating on '{stream.params.device.name}' ({stream.sample_rate} Hz)")
            print("\nStep 1/3: Stay quiet for 3 seconds (measuring ambient room noise)...")
            ambient = _record_seconds(stream, 3.0)

            print("\nStep 2/3: Snap your fingers 3-5 times over 6 seconds at speaking distance...")
            snaps = _record_seconds(stream, 6.0)

            print("\nStep 3/3: Speak normally and tap the desk once over 5 seconds...")
            negatives = _record_seconds(stream, 5.0)
    except AudioDeviceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    summary = compute_calibration(
        ambient_audio=ambient,
        snap_audio=snaps,
        negative_audio=negatives,
        sample_rate=stream.sample_rate,
        base_config=cfg.detector,
    )
    print("\nCalibration summary:")
    print(f"  Ambient RMS:      {summary.ambient_rms:.5f} (peak {summary.ambient_peak:.3f})")
    print(f"  Snaps captured:   {summary.snap_count}")
    print(f"  Neg false-accept: {summary.negative_false_accepts}")
    rec = summary.recommended_config
    print(
        f"  Thresholds:       snr={rec.min_snr_db}dB onset={rec.min_onset_ratio}x "
        f"crest={rec.min_crest_factor} hf/lf={rec.min_hf_lf_ratio} "
        f"max_decay={rec.max_decay_ms}ms peak>={rec.min_peak_abs}"
    )
    for w in summary.warnings:
        print(f"  WARNING: {w}")

    updated = cfg.model_copy(
        update={
            "audio": cfg.audio.model_copy(update={"device": stream.params.device.name}),
            "detector": rec,
        }
    )
    saved_path = save_config(updated, cfg_path, backup_existing=True)
    print(f"\nSaved calibrated config to {saved_path}")
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    cfg, _ = load_config(Path(args.config) if args.config else None)
    device_sel = (
        (int(args.device) if args.device.isdigit() else args.device)
        if args.device is not None
        else cfg.audio.device
    )
    try:
        with AudioCaptureStream(
            device_selector=device_sel,
            ring_buffer_seconds=max(4.0, args.duration + 1.0),
        ) as stream:
            print(
                f"Recording {args.duration:.1f}s from '{stream.params.device.name}' ({stream.sample_rate} Hz)..."
            )
            samples = _record_seconds(stream, args.duration)
            _write_wav(out_path, samples, stream.sample_rate)
    except AudioDeviceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {out_path} ({samples.shape[0]} frames)")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    fixtures_dir = Path(args.fixtures)
    manifest_path = fixtures_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"Error: manifest.json not found in {fixtures_dir}", file=sys.stderr)
        return 1

    cfg, _ = load_config(Path(args.config) if args.config else None)
    report = evaluate_manifest(
        fixtures_dir,
        detector_config=cfg.detector,
        cooldown_ms=cfg.control.cooldown_ms,
    )
    for item in report.files:
        rej = f" rejected={item.rejected_gates}" if item.rejected_gates else ""
        print(
            f"  {item.filename:<34} {item.detected_snaps}/{item.expected_snaps} "
            f"({item.sample_rate} Hz, avg_lat={item.mean_latency_ms:.1f}ms){rej}"
        )
    print("\nAggregate metrics:")
    print(
        f"  TP={report.true_positives} FP={report.false_positives} FN={report.false_negatives} "
        f"| Precision={report.precision:.3f} Recall={report.recall:.3f} F1={report.f1:.3f}"
    )
    print(
        f"  FP/hr={report.false_positives_per_hour:.1f} "
        f"| Latency P50={report.p50_latency_ms:.1f}ms P95={report.p95_latency_ms:.1f}ms"
    )
    return 0 if report.false_negatives == 0 and report.false_positives == 0 else 2


def _cmd_voice_setup(args: argparse.Namespace) -> int:
    target = Path(args.dir) if args.dir else None
    try:
        model_dir = download_vosk_model(target_dir=target, progress_cb=print)
    except Exception as exc:
        print(f"Error downloading Vosk model: {exc}", file=sys.stderr)
        return 1
    if not is_vosk_installed():
        print('\nNote: install the optional voice dependency with: pip install -e ".[voice]"')
    print(
        f"\nVoice model ready. Run: snapslide run --input-mode voice --dry-run (model: {model_dir})"
    )
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config) if args.config else get_default_config_path()
    cfg, warning = load_config(cfg_path)
    print(f"SnapSlide {__version__}")
    print(f"Python:  {sys.version.split()[0]} ({sys.platform})")
    print(f"Config:  {cfg_path} ({'exists' if cfg_path.exists() else 'defaults'})")
    if warning:
        print(f"Warning: {warning}")
    print(
        f"Input:   {cfg.control.input_mode.value} | Backend: {cfg.control.output_backend.value} "
        f"| Mode: {cfg.control.gesture_mode.value}"
    )
    model_path = resolve_model_path(cfg.voice.model_path)
    print(
        f"Voice:   vosk={'installed' if is_vosk_installed() else 'missing'} "
        f"| model={model_path} ({'exists' if model_path.exists() else 'missing'})"
    )

    try:
        dev = resolve_input_device(cfg.audio.device)
        params = negotiate_stream_params(
            dev,
            target_block_ms=cfg.audio.target_block_ms,
            preferred_sample_rate=cfg.audio.preferred_sample_rate,
        )
        print(
            f"Mic OK:  [{dev.index}] {dev.name} | negotiated {params.sample_rate} Hz "
            f"| block {params.block_size} frames ({params.block_size / params.sample_rate * 1000:.1f} ms)"
        )
    except AudioDeviceError as exc:
        print(f"Mic ERR: {exc}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snapslide",
        description="Windows-first, audio-first finger-snap slide controller.",
    )
    parser.add_argument("--version", action="version", version=f"snapslide {__version__}")
    parser.add_argument("--config", help="Optional path to TOML config file.")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run the live SnapSlide CLI listener.")
    p_run.add_argument("--device", help="Microphone index or name substring.")
    p_run.add_argument("--dry-run", action="store_true", help="Log actions without pressing keys.")
    p_run.add_argument("--backend", choices=[b.value for b in OutputBackend])
    p_run.add_argument("--input-mode", choices=[m.value for m in InputMode])
    p_run.add_argument("--voice-model", help="Optional path to a local Vosk model directory.")
    p_run.add_argument("--mode", choices=[m.value for m in GestureMode])
    p_run.add_argument(
        "--verbose", action="store_true", help="Enable debug logs including rejected gates."
    )
    p_run.set_defaults(func=_cmd_run)

    p_tray = sub.add_parser("tray", help="Launch the system tray app.")
    p_tray.set_defaults(func=_cmd_tray)

    p_cal = sub.add_parser("calibrate", help="Run 3-step guided room calibration.")
    p_cal.add_argument("--device", help="Microphone index or name substring.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_rec = sub.add_parser("record", help="Record a labeled WAV clip (explicit opt-in only).")
    p_rec.add_argument("output", help="Output WAV file path.")
    p_rec.add_argument("--duration", type=float, default=5.0, help="Recording length in seconds.")
    p_rec.add_argument("--device", help="Microphone index or name substring.")
    p_rec.set_defaults(func=_cmd_record)

    p_eval = sub.add_parser(
        "eval", help="Evaluate DSP detector against a manifest.json fixture folder."
    )
    p_eval.add_argument("fixtures", help="Directory containing manifest.json and WAV files.")
    p_eval.set_defaults(func=_cmd_eval)

    p_dev = sub.add_parser("devices", help="List available input microphone devices.")
    p_dev.set_defaults(func=_cmd_devices)

    p_diag = sub.add_parser("diagnose", help="Inspect config, Python, and audio device readiness.")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_voice = sub.add_parser(
        "voice-setup",
        help="Download the offline Vosk English model for voice-command mode (opt-in).",
    )
    p_voice.add_argument("--dir", help="Optional parent directory for downloaded speech models.")
    p_voice.set_defaults(func=_cmd_voice_setup)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))
