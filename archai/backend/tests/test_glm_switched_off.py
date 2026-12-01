"""A server may leave GLM-OCR out: an empty GLMOCR_OLLAMA_HOST switches it off.

An empty host used to mean "localhost:11434". A server without Ollama tried
that address for every fallback, and /api/health reported the missing Ollama
as a fault, so a deployment that reads with the segmented engine only showed
"Some features are unavailable" to every visitor (2026-12-01). GLM-OCR through
Ollama 0.40.6 loops on the reference pages, so leaving it out is a choice a
deployment has reason to make.
"""

from __future__ import annotations

import pytest

from app.config import Settings, settings
from app.routers import health
from app.services import glm_ollama_ocr
from app.services.glm_ollama_ocr import GlmOcrSwitchedOff, GlmOllamaOcrError


def test_it_is_on_unless_the_host_is_emptied() -> None:
    assert Settings.model_fields["glmocr_ollama_host"].default == "http://localhost:11434"


@pytest.mark.parametrize(("host", "off"), [("", True), ("   ", True), ("http://localhost:11434", False)])
def test_an_empty_host_switches_it_off(host: str, off: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "glmocr_ollama_host", host)
    assert glm_ollama_ocr.switched_off() is off


def test_switched_off_a_reading_is_refused_before_anything_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "glmocr_ollama_host", "")
    monkeypatch.setattr(glm_ollama_ocr, "preprocess_variants", lambda *a, **k: pytest.fail("the image must not be prepared"))
    monkeypatch.setattr(glm_ollama_ocr, "ollama_extract", lambda *a, **k: pytest.fail("Ollama must not be asked"))
    with pytest.raises(GlmOcrSwitchedOff) as refused:
        glm_ollama_ocr.run_glm_ollama_ocr(b"not read", image_ref="page-1")
    assert isinstance(refused.value, GlmOllamaOcrError)  # callers that handle a GLM-OCR failure handle this too
    assert "GLMOCR_OLLAMA_HOST" in str(refused.value)


def test_switched_off_health_reports_no_fault_and_asks_nobody(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "glmocr_ollama_host", "")
    monkeypatch.setattr(health.requests, "get", lambda *a, **k: pytest.fail("Ollama must not be asked"))
    check = health._check_ollama()
    assert check["ok"] is True
    assert "switched off" in check["detail"]


def test_a_host_that_does_not_answer_is_still_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "glmocr_ollama_host", "http://127.0.0.1:9")
    monkeypatch.setattr(health, "_ollama_cache", None)
    assert health._check_ollama()["ok"] is False
