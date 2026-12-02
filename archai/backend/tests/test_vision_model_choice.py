"""The model that looks at a region is the one the comparison found best (eval/vision/README.md).

Five vision models were each asked what 19 manuscript pictures depict
(2026-12-02). The default is the one that named most subjects, and among
equals the fewest wrongly; the fallback is the next. A default changed
without a measurement, or a measurement not followed by the default, fails.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.services import model_router, provider_thinking

VISION = Path(__file__).resolve().parents[1] / "eval" / "vision"
RESULTS = json.loads((VISION / "results.json").read_text(encoding="utf-8"))


def _ranked() -> list[str]:
    models = RESULTS["models"]
    return sorted(models, key=lambda name: (-models[name]["right"], models[name]["wrong"]))


def test_the_default_and_the_fallback_are_the_two_best_measured() -> None:
    first, second = _ranked()[:2]
    assert (first, second) == ("gemma-4-31b-it", "qwen3.5-397b-a17b")
    assert Settings.model_fields["label_visual_model"].default == first
    assert Settings.model_fields["saia_label_analysis_model"].default == first
    assert Settings.model_fields["label_visual_fallback_model"].default == second


def test_every_answer_of_a_picture_is_accounted_for() -> None:
    for name, tally in RESULTS["models"].items():
        assert tally["right"] + tally["unnamed"] + tally["wrong"] + tally["failed"] == RESULTS["pictures"], name


def test_both_take_images_and_neither_thinks_regardless() -> None:
    for field in ("label_visual_model", "label_visual_fallback_model"):
        model = Settings.model_fields[field].default
        assert model_router.is_vision_model(model), model
        assert not provider_thinking.thinks_regardless(model), model


def test_the_key_and_the_reading_cover_the_same_pictures() -> None:
    key = json.loads((VISION / "answer_key.json").read_text(encoding="utf-8"))["items"]
    assert len(key) == RESULTS["pictures"]
    verdicts = json.loads((VISION / "read_by_hand.json").read_text(encoding="utf-8"))["verdicts"]
    for entry, (verdict, _said) in verdicts.items():
        model, picture = entry.split(":")
        assert model in RESULTS["models"] and picture in key, entry
        assert verdict in {"right", "unnamed", "wrong"}, entry
    # What was read by hand is what the table counts as unnamed or wrong.
    for name, tally in RESULTS["models"].items():
        read = [verdict for entry, (verdict, _said) in verdicts.items() if entry.startswith(f"{name}:")]
        assert read.count("wrong") == tally["wrong"], name
        assert read.count("unnamed") == tally["unnamed"], name
