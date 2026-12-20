"""Unit tests for voice phrase normalization, grammar generation, and matching."""

from __future__ import annotations

import json

from snapslide.core.events import SlideAction
from snapslide.voice.phrases import PhraseMatcher, build_grammar_json, normalize_transcript


def test_normalize_transcript_strips_punctuation_and_collapses_whitespace() -> None:
    assert normalize_transcript("  Next,  SLIDE!! ") == "next slide"
    assert normalize_transcript("Previous-slide?") == "previous slide"
    assert normalize_transcript("...") == ""


def test_build_grammar_json_dedupes_and_appends_unk() -> None:
    raw = build_grammar_json(["Next", "next"], ["Back"])
    parsed = json.loads(raw)
    assert parsed == ["next", "back", "[unk]"]


def test_exact_phrase_matcher_ignores_mid_sentence_and_unk() -> None:
    matcher = PhraseMatcher(["next"], ["back"], require_exact=True)
    assert matcher.match_text("next") == ("next", SlideAction.NEXT)
    assert matcher.match_text("BACK!") == ("back", SlideAction.PREVIOUS)
    assert matcher.match_text("so next we see") is None
    assert matcher.match_text("[unk]") is None


def test_substring_phrase_matcher_matches_word_boundaries() -> None:
    matcher = PhraseMatcher(["next"], ["back"], require_exact=False)
    assert matcher.match_text("let us go to the next one please") == ("next", SlideAction.NEXT)
    assert matcher.match_text("go back now") == ("back", SlideAction.PREVIOUS)
    assert matcher.match_text("nextdoor") is None


def test_partial_to_final_deduplication() -> None:
    matcher = PhraseMatcher(["next"], ["back"], require_exact=True)
    assert matcher.match_partial("next") == ("next", SlideAction.NEXT)
    # Repeated partial within the same utterance is suppressed.
    assert matcher.match_partial("next") is None
    # Final matching the already-emitted partial is suppressed and resets utterance state.
    assert matcher.match_final("next") is None
    # Next utterance fires again.
    assert matcher.match_final("next") == ("next", SlideAction.NEXT)
