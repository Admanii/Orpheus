"""CLI smoke tests covering help, eval, and diagnose exit paths."""

from __future__ import annotations

from pathlib import Path

from snapslide.cli import main

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def test_cli_help_and_version(capsys) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "snapslide" in out.lower()


def test_cli_eval_on_fixtures(capsys) -> None:
    code = main(["eval", str(FIXTURES_DIR)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Precision=1.000" in out
    assert "Recall=1.000" in out
    assert "Latency P50=" in out


def test_cli_eval_missing_manifest(tmp_path: Path) -> None:
    assert main(["eval", str(tmp_path)]) == 1


def test_cli_diagnose_includes_voice_status(capsys, tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    main(["--config", str(cfg_path), "diagnose"])
    out = capsys.readouterr().out
    assert "Input:" in out
    assert "Voice:" in out
    assert "vosk=" in out
