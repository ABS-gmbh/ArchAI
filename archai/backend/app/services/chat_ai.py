"""Chat AI proxy utilities for GWDG OpenAI-compatible API."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
import os
import re
import time
from typing import Any

from app.services.public_errors import RequestRefused, rate_limited
from app.config import settings
from app.services import provider_key, provider_retry, provider_thinking, setup_notices
from app.services.model_router import (
    chat_stage_from_context,
    fallback_models_for_stage,
    get_task_model_assignments,
    is_vision_model,
    model_for_chat_stage,
    model_kind,
    task_models_not_offered,
)
from app.services.answer_authorities import authorities_named, authority_records
from app.services.citation_lines import citation_lines
from app.services.chat_presentation import (
    _build_stage_metadata,
    _chat_inspection_payload,
    _format_linked_entity_evidence,
    _format_rag_debug_markdown,
    _format_rag_presentation_markdown,
    _format_unresolved_mention_evidence,
    _format_retrieval_notice,
    _format_verification_appendix,
    _normalize_translation_output,
    _short_text,
    _translation_inspection_payload,
)

ARCHAI_SYSTEM_PROMPT = (
    "You are ArchAI, a manuscript research and extraction assistant. "
    "Be precise, cite uncertainty explicitly, and provide structured JSON when the user asks for structured outputs."
)
LEGACY_SAIA_MODEL_FALLBACKS = [
    "internvl3.5-30b-a3b",
    "mistral-large-3-675b-instruct-2512",
    "gemma-3-27b-it",
    "medgemma-27b-it",
]
# None: provider_retry already makes a call that met a 5xx once more; a
# second model is still tried after it.
_TRANSIENT_CHAT_RETRY_DELAYS: tuple[float, ...] = ()
log = logging.getLogger(__name__)


class ChatConfigError(RuntimeError):
    """Raised when Chat AI configuration is incomplete."""


def _require_api_key() -> str:
    key = str(
        settings.chat_ai_api_key
        or os.getenv("CHAT_AI_API_KEY", "")
        or settings.saia_api_key
        or settings.archai_chat_ai_api_key
        or settings.archai_saia_api_key
        or os.getenv("SAIA_API_KEY", "")
        or os.getenv("ARCHAI_CHAT_AI_API_KEY", "")
        or os.getenv("ARCHAI_SAIA_API_KEY", "")
        or ""
    ).strip()
    if not key:
        raise ChatConfigError(
            "Chat API key not configured. Set CHAT_AI_API_KEY (or SAIA_API_KEY) in backend/.env or environment."
        )
    # A key again: a later failure is a new streak, logged again (setup_notices).
    setup_notices.resolved(setup_notices.CHAT_KEY)
    return key


def _base_url() -> str:
    return str(
        settings.chat_ai_base_url
        or os.getenv("CHAT_AI_BASE_URL", "")
        or settings.saia_base_url
        or settings.archai_chat_ai_base_url
        or os.getenv("SAIA_BASE_URL", "")
        or "https://chat-ai.academiccloud.de/v1"
    ).strip().rstrip("/")


def _default_model(context: dict[str, Any] | None = None, *, prefer_vision: bool = False) -> str:
    return model_for_chat_stage(chat_stage_from_context(context), prefer_vision=prefer_vision)


def _create_client() -> Any:
    try:
        from openai import OpenAI  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("openai package is required for chat proxy support.") from exc
    # The SDK's own default is 600 s per attempt, with two retries; what is
    # tried again is decided by provider_retry, around each call.
    # provider_key notes what the provider answers about the key on every call.
    return OpenAI(
        api_key=_require_api_key(),
        base_url=_base_url(),
        timeout=settings.chat_ai_timeout_seconds,
        max_retries=0,
        http_client=provider_key.http_client(),
    )


def _raw_server_models(client: Any) -> list[str]:
    response = provider_retry.call(client.models.list)
    models: list[str] = []
    seen: set[str] = set()
    for item in getattr(response, "data", []) or []:
        model_id = str(getattr(item, "id", "") or "").strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        models.append(model_id)
    provider_key.record_offered(models)  # for health's task_models check, which asks nothing
    return models


def _messages_include_image(messages: Sequence[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and str(block.get("type") or "").strip().lower() == "image_url":
                return True
    return False


def _is_model_not_found_error(exc: Exception) -> bool:
    # A model the provider declines for this key (403 "Not authorized to access
    # this Model") is as unusable as one it does not have (2026-11-25).
    if provider_key.is_model_not_offered(exc):
        return True
    text = str(exc).lower()
    return (
        "model not found" in text
        or "unknown model" in text
        or "does not exist" in text
        or "invalid model" in text
    )


def _is_transient_upstream_error(exc: Exception) -> bool:
    text = str(exc or "").lower()
    return any(
        token in text
        for token in (
            "502",
            "503",
            "504",
            "proxy error",
            "bad gateway",
            "gateway timeout",
            "error reading from remote server",
            "upstream server",
            "temporarily unavailable",
        )
    )


def _friendly_upstream_error(exc: Exception) -> str:
    if _is_transient_upstream_error(exc):
        return "Upstream chat provider temporarily failed (502/503 proxy error). Please retry."
    return str(exc)


def _choose_retry_model(
    requested_model: str,
    available_models: Sequence[str],
    prefer_vision: bool,
    stage: str | None = None,
) -> str | None:
    if not available_models:
        return None

    normalized = {model.lower(): model for model in available_models}
    for candidate in fallback_models_for_stage(stage, prefer_vision=prefer_vision):
        match = normalized.get(candidate.lower())
        if match and match != requested_model:
            return match

    configured_default = model_for_chat_stage(stage, prefer_vision=prefer_vision)
    default_match = normalized.get(configured_default.lower())
    if default_match and default_match != requested_model:
        return default_match

    for candidate in LEGACY_SAIA_MODEL_FALLBACKS:
        match = normalized.get(candidate.lower())
        if match and match != requested_model:
            return match

    if prefer_vision:
        for model in available_models:
            if is_vision_model(model) and model != requested_model:
                return model

    for model in available_models:
        if model != requested_model:
            return model
    return None


def _run_chat_call_with_retries(
    *,
    client: Any,
    selected_model: str,
    prefer_vision: bool,
    stage: str | None,
    runner: Any,
) -> tuple[Any, str]:
    transient_attempt = 0
    fallback_checked = False

    while True:
        try:
            return runner(selected_model), selected_model
        except Exception as exc:
            if _is_model_not_found_error(exc):
                available_models: list[str] = []
                try:
                    available_models = _raw_server_models(client)
                except Exception:
                    available_models = []
                retry_model = _choose_retry_model(
                    selected_model,
                    available_models,
                    prefer_vision,
                    stage=stage,
                )
                if not retry_model:
                    raise
                # Once per model and process: the operator learns which model
                # to configure; readers get the answer from the one used.
                setup_notices.report_once(
                    f"model-not-offered:{selected_model}",
                    f"The configured model {selected_model} is not offered by the provider; {retry_model} was used instead.",
                )
                selected_model = retry_model
                transient_attempt = 0
                fallback_checked = True
                continue

            if _is_transient_upstream_error(exc):
                if transient_attempt < len(_TRANSIENT_CHAT_RETRY_DELAYS):
                    delay = _TRANSIENT_CHAT_RETRY_DELAYS[transient_attempt]
                    transient_attempt += 1
                    time.sleep(delay)
                    continue

                if not fallback_checked:
                    available_models = []
                    try:
                        available_models = _raw_server_models(client)
                    except Exception:
                        available_models = []
                    retry_model = _choose_retry_model(
                        selected_model,
                        available_models,
                        prefer_vision,
                        stage=stage,
                    )
                    if retry_model and retry_model != selected_model:
                        selected_model = retry_model
                        transient_attempt = 0
                        fallback_checked = True
                        continue

                raise RuntimeError(_friendly_upstream_error(exc)) from exc

            raise


def list_available_models() -> dict[str, Any]:
    assignments = get_task_model_assignments()
    models: list[str] = []
    listed_ok = False
    # Whether the list below is the provider's: "ok", or the configured names
    # because it "refused" the key or was "unreachable". It used to be the
    # configured names either way, and a refused key looked like a healthy list.
    provider = "ok"
    try:
        client = _create_client()
        models = _raw_server_models(client)
        listed_ok = True
    except ChatConfigError:
        raise
    except Exception as exc:
        models = []
        provider = "refused" if provider_key.is_refusal(exc) else "unreachable"

    seen: set[str] = set()
    unique_models: list[str] = []
    for model in models:
        if model in seen:
            continue
        seen.add(model)
        unique_models.append(model)

    preferred_models = [
        assignments.chat_rag_model,
        assignments.translation_model,
        assignments.label_visual_model,
        assignments.label_visual_fallback_model,
        assignments.verifier_model,
    ]
    configured_unoffered: list[str] = []
    if listed_ok:
        # The provider's list as it is: a configured model it lacks is named
        # in not_offered and in models_info (offered false), not offered here.
        for preferred in preferred_models:
            if preferred and preferred not in seen and preferred not in configured_unoffered:
                configured_unoffered.append(preferred)
    else:
        # The list could not be read: the configured names, so the workspace still renders.
        # In the order of the tasks, the chat model first. A model named for
        # two tasks keeps the place of its first: put in from the last task
        # backwards, it took the place of its last, and the chat model stopped
        # leading the list once it was also label analysis's fallback.
        configured = [model for model in dict.fromkeys(preferred_models) if model and model not in seen]
        unique_models = [*configured, *unique_models]
        seen.update(configured)
        for fallback in LEGACY_SAIA_MODEL_FALLBACKS:
            if fallback not in seen:
                unique_models.append(fallback)
                seen.add(fallback)

    return {
        "models": unique_models,
        # Each model in words for a client: what it is for, whether it takes
        # images, whether it thinks before answering however it is asked
        # (slow to start), and whether the provider offers it (null: its list
        # could not be read).
        "models_info": [
            _model_info(model, offered=(model in seen) if listed_ok else None)
            for model in [*unique_models, *configured_unoffered]
        ],
        "provider": provider,
        # Each configured task model the provider's own list lacks (only when the list is the provider's).
        "not_offered": task_models_not_offered(models) if listed_ok else {},
        "default_model": assignments.chat_rag_model,
        "vision_models": [model for model in unique_models if is_vision_model(model)],
        "task_models": assignments.as_payload(),
    }


def _model_info(model: str, *, offered: bool | None) -> dict[str, Any]:
    return {
        "id": model,
        "kind": model_kind(model),
        "takes_images": is_vision_model(model),
        "thinks_first": provider_thinking.thinks_regardless(model),
        "offered": offered,
    }


def _context_to_system_message(context: dict[str, Any] | None) -> str:
    if not context:
        return ARCHAI_SYSTEM_PROMPT

    lines = [ARCHAI_SYSTEM_PROMPT, "", "Document context:"]
    doc_id = context.get("document_id")
    filename = context.get("filename")
    page_index = context.get("current_page_index")
    page_total = context.get("page_count")
    transcript = context.get("transcript")
    authority_report = context.get("authority_report")
    ocr_run_id = context.get("ocr_run_id") or context.get("run_id")
    chat_stage = context.get("chat_stage")
    document_language = context.get("document_language")
    document_year = context.get("document_year")
    place_or_origin = context.get("place_or_origin")
    script_family = context.get("script_family")
    document_type = context.get("document_type")
    document_notes = context.get("document_notes")

    if doc_id is not None:
        lines.append(f"- document_id: {doc_id}")
    if ocr_run_id is not None:
        lines.append(f"- ocr_run_id: {ocr_run_id}")
    if chat_stage is not None:
        lines.append(f"- chat_stage: {chat_stage}")
    if filename is not None:
        lines.append(f"- filename: {filename}")
    if page_index is not None:
        lines.append(f"- current_page_index: {page_index}")
    if page_total is not None:
        lines.append(f"- page_count: {page_total}")
    if document_language:
        lines.append(f"- document_language: {document_language}")
    if document_year:
        lines.append(f"- document_year: {document_year}")
    if place_or_origin:
        lines.append(f"- place_or_origin: {place_or_origin}")
    if script_family:
        lines.append(f"- script_family: {script_family}")
    if document_type:
        lines.append(f"- document_type: {document_type}")
    if document_notes:
        lines.append("- document_notes:")
        lines.append(str(document_notes)[:1000])
    if transcript:
        lines.append("- transcript_snippet:")
        lines.append(str(transcript)[:1500])
    if authority_report:
        lines.append("- authority_report_snippet:")
        lines.append(str(authority_report)[:2000])
    if str(chat_stage or "").strip().lower() == "translation":
        source_language = str(document_language or "the source language").strip() or "the source language"
        lines.append("- translation_stage_instructions:")
        lines.append(
            f"Translate the authoritative transcript from {source_language} into English as a coherent passage. "
            "Use passage-level context to resolve likely orthographic, scribal, or OCR distortions when the intended sense is reasonably clear. "
            "Do not produce a token-by-token gloss, do not describe the manuscript page, do not inflate a damaged passage into a longer narrative than the source supports, and return only the English translation."
        )
        if "old french" in source_language.lower():
            lines.append(
                "- old_french_translation_note: Treat spelling variation and inflectional variation as expected features of Old French and prefer the best contextually supported modern English rendering."
            )
        lines.append(
            "- translation_scope_note: Keep the translation roughly proportional to the source passage. Do not turn unclear tokens into confident people, places, or plot details unless the passage clearly supports them."
        )
        lines.append(
            "- translation_uncertainty_note: If a clause remains too corrupt to interpret confidently, compress that local span with [unclear] instead of inventing narrative connective tissue, repeated moral commentary, or translator notes."
        )
    if str(chat_stage or "").strip().lower() == "entity_qa":
        lines.append("- entity_answer_style:")
        lines.append(
            "List linked entities first with source IDs and confidence, then unresolved mentions with reasons. "
            "Do not dump raw audit traces or internal reports."
        )

    return "\n".join(lines)


# ── RAG evidence injection ──────────────────────────────────────────────

_RAG_INSTRUCTION = (
    "\n\nYou have been given three evidence strata: OCR_CHUNK_EVIDENCE, "
    "LINKED_ENTITY_EVIDENCE, and UNRESOLVED_MENTION_EVIDENCE. "
    "Each OCR_CHUNK_EVIDENCE block opens with a label such as [1]. When "
    "quoting or paraphrasing manuscript text you MUST cite the block it comes "
    "from by its label alone, right after the sentence, as [1] or [2][3]. "
    "Do not write run ids, chunk ids, asset refs or offsets in the answer.  "
    "Use LINKED_ENTITY_EVIDENCE for canonical identity, authority IDs, "
    "and concise entity summaries. Use UNRESOLVED_MENTION_EVIDENCE to "
    "state uncertainty plainly instead of inventing identifications. "
    "Do not invent quotes outside the evidence.  If the evidence does "
    "not answer the question, say plainly that the sources for this page "
    "do not contain the answer; do not supply page content, quotations, "
    "names or readings from general knowledge.  Background that is not in "
    "the evidence must be labelled as not coming from the page."
)

# Retrieval ran over this page and found nothing to cite. Without a word to the
# model, the old instruction never appeared at all and the answer described the
# page from general knowledge.
_NO_EVIDENCE_INSTRUCTION = (
    "\n\nNo passage of this page's transcription was retrieved for this "
    "question.  Say that the sources for this page do not contain the answer "
    "instead of describing page content; any general background must be "
    "labelled as not coming from the page."
)

# The same situation, but the client sent the page's transcript, which the
# context block puts in the prompt as transcript_snippet. That snippet is page
# text the model may use; telling it the sources hold nothing contradicted the
# prompt and refused "what does the first line say?" on a gate-refused page.
_NO_EVIDENCE_WITH_TRANSCRIPT_INSTRUCTION = (
    "\n\nSearch retrieved no passage of this page for this question.  The only "
    "page text available is the transcript_snippet in the document context: it "
    "was not searched, and it may be unreliable{gate}.  Answer from that snippet "
    "alone if it holds the answer; if it does not, say that the sources for this "
    "page do not contain the answer.  Do not add page content, quotations, names "
    "or readings from general knowledge; any general background must be labelled "
    "as not coming from the page."
)
_GATE_CLAUSE = " (the OCR quality gate did not allow search on this transcription)"


def _transcript_in_context(context: dict[str, Any] | None) -> bool:
    return bool(str((context or {}).get("transcript") or "").strip())


def _client_note(note: str) -> str:
    """A retrieval note without the exception text behind it.

    rag_store's notes end with the exception message ("dense ranking
    unavailable: <model>: <error>"), which can carry URLs, paths or request
    details; the client gets the reason, the log keeps the detail.
    """
    return str(note).split(":", 1)[0].strip()


class RetrievedEvidence(str):
    """Evidence text for the prompt, plus how retrieval went (``.retrieval``) and what its labels stand for (``.sources``).

    A ``str`` so existing callers keep working; ``retrieval`` is the dict
    returned to clients under the ``retrieval`` key (see :func:`_retrieval_status`),
    ``sources`` the list of :func:`rag_store.evidence_sources`.
    """

    retrieval: dict[str, Any]
    sources: list[dict[str, Any]]
    # The text of each run the sources come from (by run id), kept to find the
    # lines an answer's citations point at (:func:`_citations`).
    run_texts: dict[str, str]
    # The run's names that linking matched to an authority record
    # (:func:`answer_authorities.authority_records`), for :func:`_authorities`.
    authorities: list[dict[str, Any]]

    def __new__(
        cls,
        text: str,
        retrieval: dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
        run_texts: dict[str, str] | None = None,
        authorities: list[dict[str, Any]] | None = None,
    ) -> "RetrievedEvidence":
        obj = super().__new__(cls, text)
        obj.retrieval = retrieval
        obj.sources = list(sources or [])
        obj.run_texts = dict(run_texts or {})
        obj.authorities = list(authorities or [])
        return obj


# A citation in an answer: [1], [2][3] or [1, 4].
_CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")


def _cited_sources(answer: str, evidence: str) -> list[dict[str, Any]]:
    """The evidence labels shown to the model, each marked ``cited`` if the answer names it.

    Returned with every answer (``sources``) so a client can turn "[2]" into
    the passage, its offsets and its lines on the page.
    """
    sources = [dict(source) for source in getattr(evidence, "sources", None) or []]
    if not sources:
        return []
    cited = {number.strip() for match in _CITATION_RE.finditer(str(answer or "")) for number in re.split(r"[,;]", match.group(1))}
    for source in sources:
        source["cited"] = source["label"] in cited
    return sources


def _citations(answer: str, evidence: str) -> list[dict[str, Any]]:
    """Each label the answer cites, in order, with the page lines it points at where they can be told.

    A label stands for a block that can be the whole page; the words the
    answer quotes before a citation say which of its lines are meant
    (:mod:`app.services.citation_lines`). Returned with every answer as
    ``citations``, beside ``sources``.
    """
    sources = getattr(evidence, "sources", None) or []
    if not sources:
        return []
    return citation_lines(answer, sources, getattr(evidence, "run_texts", None) or {})


def _authorities(answer: str, evidence: str) -> list[dict[str, Any]]:
    """The authority records of the page's names that the answer writes; returned with every answer as ``authorities``."""
    return authorities_named(answer, getattr(evidence, "authorities", None) or [])


def _retrieval_status(
    *,
    chunk_mode: str,
    chunk_notes: Sequence[str],
    chunk_hits: int,
    entity_mode: str,
    entity_notes: Sequence[str],
    entity_hits: int,
    run_scoped: bool,
) -> dict[str, Any]:
    """The client-facing summary of one retrieval.

    ``status`` is one of:

    - ``ok``: every configured ranker ran.
    - ``degraded``: evidence was ranked, but a ranker was unavailable or failed
      (typically lexical-only because the embedding provider is down).
    - ``unavailable``: nothing could be searched (both rankers failed, or the
      retrieval raised).
    - ``no_searchable_run``: no run in scope is searchable (the OCR quality
      gate did not allow search, or there is no run).
    - ``not_used``: retrieval did not run (translation stage, empty question).

    ``chunk_mode`` is ``hybrid``, ``dense``, ``lexical``, ``none`` or ``error``;
    ``entity_mode`` is ``dense``, ``none`` or ``error``.
    """
    notes = [_client_note(note) for note in chunk_notes] + [f"entities: {_client_note(note)}" for note in entity_notes]
    if chunk_mode == "error":
        status = "unavailable"
    elif chunk_mode == "none":
        status = "no_searchable_run" if list(chunk_notes) == ["no searchable run in scope"] else "unavailable"
    elif chunk_notes:
        status = "degraded"
    else:
        status = "ok"
    return {
        "status": status,
        "chunk_mode": chunk_mode,
        "entity_mode": entity_mode,
        "chunk_hits": chunk_hits,
        "entity_hits": entity_hits,
        "run_scoped": run_scoped,
        "notes": notes,
    }


_RETRIEVAL_NOT_USED: dict[str, Any] = {
    "status": "not_used",
    "chunk_mode": "none",
    "entity_mode": "none",
    "chunk_hits": 0,
    "entity_hits": 0,
    "run_scoped": False,
    "notes": [],
}


def _verifier_status(verification: dict[str, Any] | None) -> str:
    """``ran``, ``unavailable`` (it failed), ``skipped`` (nothing to check) or ``disabled``."""
    if verification is not None:
        return "unavailable" if str(verification.get("assessment") or "") == "unavailable" else "ran"
    if not bool(settings.paleography_verification_enabled):
        return "disabled"
    return "skipped"


def _retrieval_payload(
    evidence_text: str, verification: dict[str, Any] | None, context: dict[str, Any] | None
) -> dict[str, Any]:
    """``.retrieval`` of the evidence plus ``verifier``: ``ran``, ``unavailable``, ``skipped`` or ``disabled``."""
    retrieval = dict(getattr(evidence_text, "retrieval", None) or _RETRIEVAL_NOT_USED)
    retrieval["notes"] = list(retrieval.get("notes") or [])
    retrieval["verifier"] = _verifier_status(verification)
    retrieval["transcript_in_context"] = _transcript_in_context(context)
    return retrieval

# "show ... evidence" on one line, or "what did you retrieve". It was one
# pattern, `\b(print|show|display|inspect)\b.*\b(rag|retrieval|evidence)\b`,
# which backtracks quadratically: a message of "show " repeated took 5.4 s at
# 80k characters with the GIL held, stalling every other request. Now the
# trigger is found first and the target searched after it, which is linear,
# and the check reads at most _RAG_INSPECTION_MAX_CHARS: it is a typed command.
_RAG_INSPECTION_TRIGGER_RE = re.compile(r"\b(?:print|show|display|inspect)\b", re.IGNORECASE)
_RAG_INSPECTION_TARGET_RE = re.compile(r"\b(?:rag|retrieval|evidence)\b", re.IGNORECASE)
_RAG_INSPECTION_PHRASE_RE = re.compile(r"\bwhat did you retrieve\b", re.IGNORECASE)
_RAG_INSPECTION_MAX_CHARS = 2000
_RAG_INSPECTION_DEBUG_RE = re.compile(r"\b(debug|detailed|verbose|json)\b", re.IGNORECASE)


def _rag_inspection_mode(query: str) -> str:
    return "debug" if _RAG_INSPECTION_DEBUG_RE.search(str(query or "")) else "presentation"


def _query_terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(token) >= 2}


def _latest_user_query(messages: Sequence[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role") or "").lower() != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and str(block.get("type", "")).lower() == "text"
            ]
            return " ".join(parts).strip()
    return ""


def _latest_substantive_user_query(messages: Sequence[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role") or "").lower() != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            candidate = content.strip()
        elif isinstance(content, list):
            candidate = " ".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and str(block.get("type", "")).lower() == "text"
            ).strip()
        else:
            candidate = ""
        if candidate and not _is_rag_inspection_query(candidate):
            return candidate
    return _latest_user_query(messages)


def _display_unresolved_type(raw_type: Any, reason: Any) -> str:
    ent_type = str(raw_type or "").strip().lower() or "unknown"
    reason_text = str(reason or "")
    if ent_type == "place" and "low_evidence_place" in reason_text:
        if "lexical=True" in reason_text:
            return "lexical/unknown"
        if "context=False" in reason_text:
            return "possible_place_unresolved"
    return ent_type


def _entity_hit_lookup(entity_hits: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    entity_scores: dict[str, float] = {}
    mention_scores: dict[str, float] = {}
    for hit in entity_hits:
        score = round(1.0 - float(hit.get("distance", 1.0)), 4)
        entity_id = str(hit.get("entity_id") or "").strip()
        mention_id = str(hit.get("mention_id") or "").strip()
        if entity_id:
            entity_scores[entity_id] = max(score, entity_scores.get(entity_id, 0.0))
        if mention_id:
            mention_scores[mention_id] = max(score, mention_scores.get(mention_id, 0.0))
    return entity_scores, mention_scores


def _structured_entity_sections(query: str, run_id: str, entity_hits: list[dict[str, Any]] | None = None) -> dict[str, list[dict[str, Any]]]:
    try:
        from app.db import pipeline_db
    except Exception:  # noqa: BLE001
        rows = []
    else:
        rows = pipeline_db.list_mention_links_for_run(run_id)
    if not rows:
        linked_from_hits: list[dict[str, Any]] = []
        unresolved_from_hits: list[dict[str, Any]] = []
        for hit in entity_hits or []:
            score = round(1.0 - float(hit.get("distance", 1.0)), 4)
            if str(hit.get("record_type") or "") == "unresolved_mention" or str(hit.get("link_status") or "").lower() != "linked":
                unresolved_from_hits.append(
                    {
                        "run_id": hit.get("run_id", ""),
                        "asset_ref": hit.get("asset_ref", ""),
                        "mention_id": hit.get("mention_id", ""),
                        "mention_surface": hit.get("mention_surface", ""),
                        "probable_type": _display_unresolved_type(
                            hit.get("entity_type", ""),
                            hit.get("reason_unresolved", ""),
                        ),
                        "reason_unresolved": _short_text(hit.get("reason_unresolved") or "", limit=120),
                        "confidence": float(hit.get("confidence") or 0.0),
                        "retrieval_score": score,
                        "chunk_id": hit.get("chunk_id", ""),
                        "offsets": f"{hit.get('start_offset', 0)}-{hit.get('end_offset', 0)}",
                        "bbox": [],
                        "evidence_excerpt": _short_text(hit.get("text") or ""),
                    }
                )
            else:
                mention_surface = str(hit.get("mention_surface") or "").strip()
                linked_from_hits.append(
                    {
                        "run_id": hit.get("run_id", ""),
                        "asset_ref": hit.get("asset_ref", ""),
                        "entity_id": hit.get("entity_id", ""),
                        "canonical_label": hit.get("canonical_label", ""),
                        "mention_surfaces": [mention_surface] if mention_surface else [],
                        "entity_type": hit.get("entity_type", ""),
                        "authority_source": hit.get("authority_source", ""),
                        "authority_id": hit.get("authority_id", ""),
                        "wikidata_qid": hit.get("wikidata_qid", ""),
                        "viaf_id": hit.get("viaf_id", ""),
                        "geonames_id": hit.get("geonames_id", ""),
                        "confidence": float(hit.get("confidence") or 0.0),
                        "retrieval_score": score,
                        "chunk_id": hit.get("chunk_id", ""),
                        "offsets": f"{hit.get('start_offset', 0)}-{hit.get('end_offset', 0)}",
                        "bbox": [],
                        "evidence_excerpt": _short_text(hit.get("text") or ""),
                    }
                )
        return {"linked": linked_from_hits[:4], "unresolved": unresolved_from_hits[:4]}

    terms = _query_terms(query)
    entity_scores, mention_scores = _entity_hit_lookup(entity_hits or [])
    preferred_entity_ids = set(entity_scores)
    preferred_mention_ids = set(mention_scores)

    def _matches_query(row: dict[str, Any]) -> bool:
        if not terms:
            return True
        haystack = " ".join(
            [
                str(row.get("surface") or ""),
                str(row.get("canonical_label") or ""),
                str(row.get("entity_type") or ""),
                str(row.get("ent_type") or ""),
                str(row.get("reason") or ""),
                str(row.get("link_status") or ""),
            ]
        ).lower()
        return any(term in haystack for term in terms)

    linked_rows = [row for row in rows if str(row.get("link_status") or "").lower() == "linked"]
    unresolved_rows = [row for row in rows if str(row.get("link_status") or "").lower() != "linked"]

    if preferred_entity_ids or preferred_mention_ids:
        prioritized_linked = [
            row for row in linked_rows
            if str(row.get("entity_id") or "") in preferred_entity_ids
            or str(row.get("mention_id") or "") in preferred_mention_ids
        ]
        prioritized_unresolved = [
            row for row in unresolved_rows
            if str(row.get("mention_id") or "") in preferred_mention_ids
        ]
    else:
        prioritized_linked = [row for row in linked_rows if _matches_query(row)]
        prioritized_unresolved = [row for row in unresolved_rows if _matches_query(row)]

    if not prioritized_linked:
        prioritized_linked = sorted(
            linked_rows,
            key=lambda row: float(row.get("confidence") or 0.0),
            reverse=True,
        )[:4]
    if not prioritized_unresolved:
        prioritized_unresolved = sorted(
            unresolved_rows,
            key=lambda row: float(row.get("confidence") or 0.0),
            reverse=True,
        )[:4]

    grouped_linked: dict[str, dict[str, Any]] = {}
    for row in prioritized_linked:
        entity_id = str(row.get("entity_id") or "").strip() or f"mention:{row.get('mention_id', '')}"
        current = grouped_linked.get(entity_id)
        confidence = float(row.get("confidence") or 0.0)
        row_entity_score = entity_scores.get(entity_id, 0.0)
        mention_surface = str(row.get("surface") or "").strip()
        if not current:
            grouped_linked[entity_id] = {
                "run_id": row.get("run_id", ""),
                "asset_ref": row.get("asset_ref", ""),
                "entity_id": entity_id,
                "canonical_label": str(row.get("canonical_label") or mention_surface),
                "entity_type": str(row.get("entity_type") or row.get("ent_type") or ""),
                "authority_source": str(row.get("authority_source") or ""),
                "authority_id": str(row.get("authority_id") or ""),
                "wikidata_qid": str(row.get("wikidata_qid") or ""),
                "viaf_id": str(row.get("viaf_id") or ""),
                "geonames_id": str(row.get("geonames_id") or ""),
                "confidence": confidence,
                "retrieval_score": row_entity_score,
                "chunk_id": str(row.get("chunk_id") or ""),
                "offsets": f"{row.get('evidence_start_offset', row.get('start_offset', 0))}-{row.get('evidence_end_offset', row.get('end_offset', 0))}",
                "bbox": row.get("bbox_json") if isinstance(row.get("bbox_json"), list) else [],
                "evidence_excerpt": _short_text(row.get("evidence_raw_text") or ""),
                "mention_surfaces": [mention_surface] if mention_surface else [],
            }
        else:
            current["confidence"] = max(confidence, float(current.get("confidence") or 0.0))
            current["retrieval_score"] = max(row_entity_score, float(current.get("retrieval_score") or 0.0))
            if mention_surface and mention_surface not in current["mention_surfaces"]:
                current["mention_surfaces"].append(mention_surface)

    unresolved_payload: list[dict[str, Any]] = []
    for row in prioritized_unresolved[:4]:
        mention_id = str(row.get("mention_id") or "").strip()
        unresolved_payload.append(
            {
                "run_id": row.get("run_id", ""),
                "asset_ref": row.get("asset_ref", ""),
                "mention_id": mention_id,
                "mention_surface": str(row.get("surface") or ""),
                "probable_type": _display_unresolved_type(
                    row.get("ent_type") or "",
                    row.get("reason") or "",
                ),
                "reason_unresolved": _short_text(row.get("reason") or "", limit=120),
                "confidence": float(row.get("confidence") or 0.0),
                "retrieval_score": mention_scores.get(mention_id, 0.0),
                "chunk_id": str(row.get("chunk_id") or ""),
                "offsets": f"{row.get('evidence_start_offset', row.get('start_offset', 0))}-{row.get('evidence_end_offset', row.get('end_offset', 0))}",
                "bbox": row.get("bbox_json") if isinstance(row.get("bbox_json"), list) else [],
                "evidence_excerpt": _short_text(row.get("evidence_raw_text") or ""),
            }
        )

    linked_payload = sorted(
        grouped_linked.values(),
        key=lambda row: (float(row.get("retrieval_score") or 0.0), float(row.get("confidence") or 0.0)),
        reverse=True,
    )[:4]
    return {"linked": linked_payload, "unresolved": unresolved_payload}


def _is_rag_inspection_query(query: str) -> bool:
    text = str(query or "")[:_RAG_INSPECTION_MAX_CHARS]
    if _RAG_INSPECTION_PHRASE_RE.search(text):
        return True
    for line in text.splitlines():
        trigger = _RAG_INSPECTION_TRIGGER_RE.search(line)
        if trigger and _RAG_INSPECTION_TARGET_RE.search(line, trigger.end()):
            return True
    return False


def _format_rag_inspection_markdown(payload: dict[str, Any]) -> str:
    return _format_rag_presentation_markdown(payload)


def _rag_inspection_response(messages: Sequence[dict[str, Any]], context: dict[str, Any] | None) -> dict[str, Any] | None:
    started_at = time.perf_counter()
    question = _latest_user_query(messages)
    if not _is_rag_inspection_query(question):
        return None
    mode_used = _rag_inspection_mode(question)
    model_used = get_task_model_assignments().embedding_model
    run_id = str((context or {}).get("ocr_run_id") or (context or {}).get("run_id") or "").strip()
    if not run_id:
        duration_ms = (time.perf_counter() - started_at) * 1000
        stage_metadata = _build_stage_metadata(
            stage_name="rag_inspection",
            model_used=model_used,
            mode_used=mode_used,
            duration_ms=duration_ms,
        )
        return {
            "answer": "No OCR run is available for RAG inspection on this page.",
            "text": "No OCR run is available for RAG inspection on this page.",
            "model": "rag-inspection",
            "context_used": bool(context),
            "stage_metadata": stage_metadata,
            "inspection": {
                "input_source_summary": {
                    "query": question,
                    "run_id": None,
                },
                "model_used": model_used,
                "evidence_used": {
                    "ocr_chunk_evidence": 0,
                    "linked_entity_evidence": 0,
                    "unresolved_mention_evidence": 0,
                },
                "final_output": "No OCR run is available for RAG inspection on this page.",
                "confidence_or_assessment": None,
                "stage_metadata": stage_metadata,
            },
            "verification": None,
        }
    query = _latest_substantive_user_query(messages)
    payload = build_rag_evidence_for_debug(query, run_id)
    duration_ms = (time.perf_counter() - started_at) * 1000
    stage_metadata = _build_stage_metadata(
        stage_name="rag_inspection",
        model_used=model_used,
        mode_used=mode_used,
        duration_ms=duration_ms,
    )
    text_key = "debug_markdown" if mode_used == "debug" else "presentation_markdown"
    inspection_text = str(payload.get(text_key) or payload.get("inspection_markdown") or "")
    return {
        "answer": inspection_text,
        "text": inspection_text,
        "model": "rag-inspection",
        "context_used": bool(context),
        "stage_metadata": stage_metadata,
        "inspection": {
            "input_source_summary": {
                "query": payload.get("query", ""),
                "run_id": payload.get("run_id", ""),
            },
            "model_used": model_used,
            "evidence_used": {
                "ocr_chunk_evidence": len(payload.get("ocr_chunk_evidence", [])),
                "linked_entity_evidence": len(payload.get("linked_entity_evidence", [])),
                "unresolved_mention_evidence": len(payload.get("unresolved_mention_evidence", [])),
            },
            "final_output": inspection_text,
            "confidence_or_assessment": None,
            "stage_metadata": stage_metadata,
        },
        "verification": None,
    }


def _format_structured_entity_evidence(query: str, run_id: str) -> str:
    sections = _structured_entity_sections(query, run_id)
    parts = [
        _format_linked_entity_evidence(sections["linked"]),
        _format_unresolved_mention_evidence(sections["unresolved"]),
    ]
    return "\n\n".join(part for part in parts if part)


def _retrieve_evidence(
    messages: Sequence[dict[str, Any]],
    context: dict[str, Any] | None,
) -> str:
    """Run RAG retrieval and return formatted evidence blocks (or ``""``).

    Looks at the latest user message as the query.  Optionally scopes
    to a specific ``run_id`` if one is supplied in *context*.
    """
    try:
        from app.services.rag_store import evidence_sources, format_evidence_blocks, retrieve_chunks, retrieve_entities
    except Exception as exc:  # noqa: BLE001
        log.warning("RAG retrieval unavailable: %s", exc)
        return RetrievedEvidence(
            "",
            {**_RETRIEVAL_NOT_USED, "status": "unavailable", "chunk_mode": "error", "notes": [f"retrieval import failed ({type(exc).__name__})"]},
        )

    if chat_stage_from_context(context) == "translation":
        return RetrievedEvidence("", dict(_RETRIEVAL_NOT_USED))

    query = _latest_user_query(messages)
    if not query:
        return RetrievedEvidence("", dict(_RETRIEVAL_NOT_USED))

    run_ids: list[str] | None = None
    if context:
        rid = context.get("ocr_run_id") or context.get("run_id") or context.get("document_id")
        if rid:
            run_ids = [str(rid)]

    hits: list[dict[str, Any]] = []
    entity_hits: list[dict[str, Any]] = []
    chunk_mode, chunk_notes = "none", []
    entity_mode, entity_notes = "none", []
    try:
        hits = retrieve_chunks(query, run_ids=run_ids)
        chunk_mode = str(getattr(hits, "mode", "hybrid" if hits else "none"))
        chunk_notes = list(getattr(hits, "notes", []))
    except Exception as exc:  # noqa: BLE001 - reported to the client, not raised
        log.warning("Chunk retrieval failed: %s", exc)
        hits, chunk_mode, chunk_notes = [], "error", [f"chunk retrieval failed ({type(exc).__name__})"]
    try:
        entity_hits = retrieve_entities(query, run_ids=run_ids)
        entity_mode = str(getattr(entity_hits, "mode", "dense" if entity_hits else "none"))
        entity_notes = list(getattr(entity_hits, "notes", []))
    except Exception as exc:  # noqa: BLE001
        log.warning("Entity retrieval failed: %s", exc)
        entity_hits, entity_mode, entity_notes = [], "error", [f"entity retrieval failed ({type(exc).__name__})"]
    retrieval = _retrieval_status(
        chunk_mode=chunk_mode,
        chunk_notes=chunk_notes,
        chunk_hits=len(hits),
        entity_mode=entity_mode,
        entity_notes=entity_notes,
        entity_hits=len(entity_hits),
        run_scoped=bool(run_ids),
    )

    evidence_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    run_texts: dict[str, str] = {}
    authorities: list[dict[str, Any]] = []
    if hits:
        evidence_parts.append(format_evidence_blocks(hits))
        run_texts = _run_texts(hits)
        sources = evidence_sources(hits, run_texts)

    # Debug logging
    if hits:
        try:
            from app.services.rag_debug import log_chat_evidence
            evidence_ids = [
                {
                    "chunk_id": h.get("chunk_id", ""),
                    "chunk_idx": h.get("chunk_idx", 0),
                    "offsets": f"{h.get('start_offset', 0)}-{h.get('end_offset', 0)}",
                }
                for h in hits
            ]
            log_chat_evidence(
                run_id=run_ids[0] if run_ids else None,
                asset_ref=hits[0].get("asset_ref") if hits else None,
                k=len(hits),
                evidence_ids=evidence_ids,
                query=query,
                full_evidence_text=evidence_parts[0],
            )
        except Exception:  # noqa: BLE001
            pass

    if run_ids:
        sections = _structured_entity_sections(query, run_ids[0], entity_hits)
        entity_evidence = "\n\n".join(
            part
            for part in (
                _format_linked_entity_evidence(sections["linked"]),
                _format_unresolved_mention_evidence(sections["unresolved"]),
            )
            if part
        )
        if entity_evidence:
            evidence_parts.append(entity_evidence)
        try:
            from app.db import pipeline_db

            mention_links = pipeline_db.list_mention_links_for_run(run_ids[0])
            authorities = authority_records(mention_links)
            linked_count = sum(
                1 for row in mention_links if str(row.get("link_status") or "").lower() == "linked"
            )
            unresolved_count = max(0, len(mention_links) - linked_count)
            log.info(
                "rag retrieval stage=%s run_id=%s chunk_hits=%d entity_hits=%d linked_mentions=%d unresolved_mentions=%d",
                chat_stage_from_context(context),
                run_ids[0],
                len(hits),
                len(entity_hits),
                linked_count,
                unresolved_count,
            )
        except Exception:
            pass
    else:
        log.info(
            "rag retrieval stage=%s chunk_hits=%d entity_hits=%d",
            chat_stage_from_context(context),
            len(hits),
            len(entity_hits),
        )

    return RetrievedEvidence("\n\n".join(part for part in evidence_parts if part), retrieval, sources, run_texts, authorities)


def _run_texts(hits: Sequence[dict[str, Any]]) -> dict[str, str]:
    """The text of each run the hits come from, to number the page's lines; a run that cannot be read is left out."""
    texts: dict[str, str] = {}
    try:
        from app.db import pipeline_db

        for run_id in {str(hit.get("run_id") or "") for hit in hits}:
            run = pipeline_db.get_run(run_id) if run_id else None
            sample = next(hit for hit in hits if str(hit.get("run_id") or "") == run_id)
            start, end = int(sample.get("start_offset", 0)), int(sample.get("end_offset", 0))
            # The chunks index the text the pipeline chunked: the OCR text, or its proofread version.
            for key in ("ocr_text", "proofread_text"):
                text = str((run or {}).get(key) or "")
                if text and text[start:end] == str(sample.get("text") or ""):
                    texts[run_id] = text
                    break
    except Exception as exc:  # noqa: BLE001 - line numbers are optional
        log.debug("run texts for citation lines unavailable: %s", exc)
    return texts


def build_rag_evidence_for_debug(
    query: str,
    run_id: str,
    k: int = 8,
) -> dict[str, Any]:
    """Return a debug payload showing the three RAG evidence strata."""
    started_at = time.perf_counter()
    from app.services.rag_store import retrieve_chunks, retrieve_entities, format_evidence_blocks
    from app.db import pipeline_db

    hits = retrieve_chunks(query, top_k=k, run_ids=[run_id])
    entity_hits = retrieve_entities(query, top_k=min(k, settings.rag_entity_top_k), run_ids=[run_id])
    run = pipeline_db.get_run(run_id) or {}
    sections = _structured_entity_sections(query, run_id, entity_hits)
    evidence_text = "\n\n".join(
        part
        for part in (
            format_evidence_blocks(hits) if hits else "",
            _format_linked_entity_evidence(sections["linked"]),
            _format_unresolved_mention_evidence(sections["unresolved"]),
        )
        if part
    )

    evidence_ids = [
        {
            "chunk_id": h.get("chunk_id", ""),
            "chunk_idx": h.get("chunk_idx", 0),
            "offsets": f"{h.get('start_offset', 0)}-{h.get('end_offset', 0)}",
        }
        for h in hits
    ]

    citation_example = ""
    if hits:
        h = hits[0]
        citation_example = (
            f"(asset_ref={h.get('asset_ref', '')}, "
            f"run_id={h.get('run_id', '')}, "
            f"chunk_id={h.get('chunk_id', '')}, "
            f"offsets={h.get('start_offset', 0)}-{h.get('end_offset', 0)})"
        )

    # Build individual evidence blocks for structured preview
    evidence_blocks: list[dict[str, Any]] = []
    for h in hits:
        evidence_blocks.append({
            "run_id": h.get("run_id", ""),
            "asset_ref": h.get("asset_ref", ""),
            "chunk_id": h.get("chunk_id", ""),
            "chunk_idx": h.get("chunk_idx", 0),
            "offsets": f"{h.get('start_offset', 0)}-{h.get('end_offset', 0)}",
            "text": h.get("text", ""),
        })
    payload = {
        "query": query,
        "run_id": run_id,
        "k": k,
        "hits": len(hits),
        "entity_hits": len(entity_hits),
        "extraction_summary": {
            "ocr_chunk_hits": len(hits),
            "linked_entity_hits": len(sections["linked"]),
            "unresolved_mention_hits": len(sections["unresolved"]),
        },
        "authority_summary": {
            "linked_entities": [
                {
                    "entity_id": row.get("entity_id", ""),
                    "canonical_label": row.get("canonical_label", ""),
                    "authority_source": row.get("authority_source", ""),
                    "authority_id": row.get("authority_id", ""),
                    "wikidata_qid": row.get("wikidata_qid", ""),
                    "viaf_id": row.get("viaf_id", ""),
                    "geonames_id": row.get("geonames_id", ""),
                    "confidence": row.get("confidence", 0.0),
                }
                for row in sections["linked"][:4]
            ],
            "unresolved_mentions": [
                {
                    "mention_id": row.get("mention_id", ""),
                    "mention_surface": row.get("mention_surface", ""),
                    "probable_type": row.get("probable_type", ""),
                    "reason_unresolved": row.get("reason_unresolved", ""),
                    "confidence": row.get("confidence", 0.0),
                }
                for row in sections["unresolved"][:4]
            ],
        },
        "document_metadata": {
            "asset_ref": str(run.get("asset_ref") or ""),
            "detected_language": str(run.get("detected_language") or ""),
        },
        "transcript_snippet": _short_text(
            " || ".join(str(h.get("text") or "").strip() for h in hits[:2] if str(h.get("text") or "").strip())
            or str(run.get("proofread_text") or run.get("ocr_text") or ""),
            limit=280,
        ),
        "evidence_ids": evidence_ids,
        "ocr_chunk_evidence": evidence_blocks,
        "linked_entity_evidence": sections["linked"],
        "unresolved_mention_evidence": sections["unresolved"],
        "citation_example": citation_example,
        "evidence_text": evidence_text,
        "rag_instruction": _RAG_INSTRUCTION.strip(),
    }
    payload["presentation_markdown"] = _format_rag_presentation_markdown(payload)
    payload["debug_markdown"] = _format_rag_debug_markdown(payload)
    payload["inspection_markdown"] = payload["presentation_markdown"]
    payload["stage_metadata"] = _build_stage_metadata(
        stage_name="rag_inspection",
        model_used=get_task_model_assignments().embedding_model,
        duration_ms=(time.perf_counter() - started_at) * 1000,
    )
    return payload


def _normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    role = str(message.get("role") or "user").strip().lower()
    if role not in {"system", "user", "assistant"}:
        role = "user"

    content = message.get("content")
    if isinstance(content, str):
        return {"role": role, "content": content}
    if isinstance(content, list):
        return {"role": role, "content": content}
    return {"role": role, "content": str(content or "")}


def _prepare_messages(
    messages: Sequence[dict[str, Any]],
    context: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], str]:
    if not messages:
        raise RequestRefused("At least one message is required.")

    prepared = [_normalize_message(msg) for msg in messages]
    if chat_stage_from_context(context) == "translation":
        translation_messages: list[dict[str, Any]] = []
        for message in prepared:
            content = message.get("content")
            if not isinstance(content, list):
                translation_messages.append(message)
                continue

            text_blocks: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if str(block.get("type") or "").strip().lower() != "text":
                    continue
                text_value = str(block.get("text") or "")
                if text_value:
                    text_blocks.append(text_value)

            translation_messages.append(
                {
                    "role": message.get("role", "user"),
                    "content": "\n".join(text_blocks),
                }
            )
        prepared = translation_messages
    system_prompt = _context_to_system_message(context)

    # ── RAG evidence injection ──────────────────────────────────────
    evidence = _retrieve_evidence(prepared, context)
    if evidence:
        system_prompt += _RAG_INSTRUCTION + "\n\n" + evidence
    elif (getattr(evidence, "retrieval", None) or {}).get("run_scoped"):
        if _transcript_in_context(context):
            status = (getattr(evidence, "retrieval", None) or {}).get("status")
            system_prompt += _NO_EVIDENCE_WITH_TRANSCRIPT_INSTRUCTION.format(
                gate=_GATE_CLAUSE if status == "no_searchable_run" else ""
            )
        else:
            system_prompt += _NO_EVIDENCE_INSTRUCTION

    return [{"role": "system", "content": system_prompt}, *prepared], evidence


def _extract_choice_text(choice: Any) -> str:
    delta = getattr(choice, "delta", None)
    if delta is None:
        message = getattr(choice, "message", None)
        if message is None:
            return ""
        content = getattr(message, "content", "")
        return str(content or "")

    content = getattr(delta, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if txt:
                    out.append(str(txt))
            else:
                txt = getattr(item, "text", None)
                if txt:
                    out.append(str(txt))
        return "".join(out)
    return ""


def _normalize_stream_delta(raw_delta: str, current_text: str) -> tuple[str, str]:
    """The text to append for one stream chunk, and the text so far.

    An OpenAI-compatible stream sends each chunk once, so a chunk is appended
    as it came. This used to guess at re-sent text: a chunk that repeated the
    end of the text so far was dropped, and an overlapping start was cut. Real
    answers repeat characters all the time, so "1", "3", "0", "0" reached the
    reader as "130" and a chunk id lost a digit (seen live, 2026-11-25).

    A provider that re-sends the whole text with every chunk has to be
    declared with CHAT_STREAM_CUMULATIVE; nothing is guessed from the content.
    """
    if not raw_delta:
        return "", current_text
    if settings.chat_stream_cumulative and current_text and raw_delta.startswith(current_text):
        return raw_delta[len(current_text):], raw_delta
    return raw_delta, current_text + raw_delta


def _should_run_verification(context: dict[str, Any] | None, evidence_text: str) -> bool:
    if not bool(settings.paleography_verification_enabled):
        return False
    if not context:
        return False
    if chat_stage_from_context(context) == "translation":
        return False
    if not str(context.get("ocr_run_id") or context.get("run_id") or "").strip():
        return False
    return bool(str(evidence_text or "").strip())


def _run_paleography_verification(
    *,
    question: str,
    draft_text: str,
    context: dict[str, Any] | None,
    evidence_text: str,
    answer_model: str = "",
) -> dict[str, Any] | None:
    """The verifier's verdict on *draft_text*, or None when no check applies.

    `self_check` is true when the model that checked is the one that answered
    (*answer_model*): the verifier falls back to the chat model when its own is
    not offered, and a model checking its own answer is weaker than a second
    model, which the workspace says.
    """
    if not _should_run_verification(context, evidence_text):
        return None

    def _degraded_verification(
        model_used: str, note: str = "Verifier response could not be parsed cleanly."
    ) -> dict[str, Any]:
        stage_metadata = _build_stage_metadata(
            stage_name="verification",
            model_used=model_used,
            duration_ms=0.0,
        )
        return {
            "assessment": "unavailable",
            "corrected_answer": draft_text,
            "notes": [note],
            "citations_checked": [],
            "model_used": model_used,
            "stage_metadata": stage_metadata,
            "inspection": {
                "input_source_summary": {
                    "question": question,
                    "ocr_run_id": str((context or {}).get("ocr_run_id") or (context or {}).get("run_id") or "") or None,
                },
                "model_used": model_used,
                "evidence_used": {
                    "ocr_chunk_evidence": evidence_text.count("[OCR_CHUNK_EVIDENCE]"),
                    "linked_entity_evidence": evidence_text.count("[LINKED_ENTITY_EVIDENCE]"),
                    "unresolved_mention_evidence": evidence_text.count("[UNRESOLVED_MENTION_EVIDENCE]"),
                },
                "final_output": {
                    "assessment": "unavailable",
                    "verified_answer": draft_text,
                    "notes": [note],
                    "citations_checked": [],
                },
                "confidence_or_assessment": "unavailable",
                "stage_metadata": stage_metadata,
            },
        }

    try:
        from types import SimpleNamespace

        from app.agents.paleography_verification_agent import PaleographyVerificationAgent
    except Exception:
        return _degraded_verification(str(get_task_model_assignments().verifier_model or ""))

    agent = PaleographyVerificationAgent()
    try:
        result = agent.run(
            SimpleNamespace(
                question=question,
                draft_answer=draft_text,
                transcript=str((context or {}).get("transcript") or ""),
                authority_report=str((context or {}).get("authority_report") or ""),
                evidence_text=evidence_text,
                ocr_run_id=str((context or {}).get("ocr_run_id") or (context or {}).get("run_id") or ""),
                answer_model=answer_model,
            )
        )
        return {
            "assessment": result.assessment,
            "corrected_answer": result.corrected_answer,
            "notes": result.notes,
            "citations_checked": result.citations_checked,
            "model_used": result.model_used,
            "self_check": bool(answer_model) and result.model_used == answer_model,
            "stage_metadata": result.stage_metadata,
            "inspection": result.inspection,
        }
    except Exception as exc:
        fallback_model = ""
        try:
            fallback_model = str(agent._target_model() or "")
        except Exception:
            fallback_model = str(get_task_model_assignments().verifier_model or "")
        thinking = _thinking_only_in(exc)
        if thinking is not None:
            return _degraded_verification(
                thinking.model or fallback_model,
                "The checking model spent its whole answer on thinking; the answer was not checked.",
            )
        limited = rate_limited(exc)
        if limited is not None:
            return _degraded_verification(fallback_model, f"Not checked: {limited[0]}")
        return _degraded_verification(fallback_model)


def _thinking_only_in(exc: BaseException) -> provider_thinking.ThinkingOnlyAnswer | None:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, provider_thinking.ThinkingOnlyAnswer):
            return current
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


def create_chat_completion(
    messages: Sequence[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.2,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    stage = chat_stage_from_context(context)
    inspection = _rag_inspection_response(messages, context)
    if inspection is not None:
        return inspection
    client = _create_client()
    prepared_messages, evidence_text = _prepare_messages(messages, context)
    verification_question = _latest_user_query(messages)
    prefer_vision = _messages_include_image(prepared_messages)
    if stage == "translation":
        selected_model = _default_model(context, prefer_vision=False).strip()
    else:
        selected_model = (model or "").strip()
        if not selected_model:
            selected_model = _default_model(context, prefer_vision=prefer_vision).strip()
    effective_temperature = 0.0 if stage == "translation" else float(temperature)

    def _run_completion(target_model: str) -> Any:
        return provider_thinking.create(
            client.chat.completions.create,
            model=target_model,
            messages=prepared_messages,
            temperature=effective_temperature,
            stream=False,
        )

    response, selected_model = _run_chat_call_with_retries(
        client=client,
        selected_model=selected_model,
        prefer_vision=prefer_vision,
        stage=stage,
        runner=_run_completion,
    )

    choices = list(getattr(response, "choices", []) or [])
    draft_text = _extract_choice_text(choices[0]) if choices else ""
    if stage == "translation":
        draft_text = _normalize_translation_output(
            draft_text,
            source_text=str((context or {}).get("transcript") or ""),
        )
    verification = _run_paleography_verification(
        question=verification_question,
        draft_text=draft_text,
        context=context,
        evidence_text=evidence_text,
        answer_model=selected_model,
    )
    retrieval = _retrieval_payload(evidence_text, verification, context)
    text = draft_text + _format_verification_appendix(verification) + _format_retrieval_notice(retrieval)
    duration_ms = (time.perf_counter() - started_at) * 1000
    stage_metadata = _build_stage_metadata(
        stage_name=stage,
        model_used=selected_model,
        duration_ms=duration_ms,
    )
    if stage == "translation":
        inspection_payload = _translation_inspection_payload(
            context=context,
            output_text=draft_text,
            stage_metadata=stage_metadata,
        )
    else:
        inspection_payload = _chat_inspection_payload(
            context=context,
            question=verification_question,
            output_text=draft_text,
            evidence_text=evidence_text,
            stage_metadata=stage_metadata,
            verification=verification,
        )
    log.info(
        "chat completion stage=%s model=%s prefer_vision=%s evidence_chars=%d verification=%s duration_ms=%.1f",
        stage,
        selected_model,
        prefer_vision,
        len(evidence_text),
        bool(verification),
        duration_ms,
    )
    return {
        # The answer proper; ``text`` keeps the [Verification] and [Retrieval]
        # appendices for clients written before ``answer`` existed.
        "answer": draft_text,
        "text": text,
        "model": selected_model,
        "context_used": bool(context),
        "stage_metadata": stage_metadata,
        "inspection": inspection_payload,
        "verification": verification,
        "retrieval": retrieval,
        "sources": _cited_sources(draft_text, evidence_text),
        "citations": _citations(draft_text, evidence_text),
        "authorities": _authorities(draft_text, evidence_text),
    }


def stream_chat_completion(
    messages: Sequence[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.2,
    context: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    started_at = time.perf_counter()
    stage = chat_stage_from_context(context)
    inspection = _rag_inspection_response(messages, context)
    if inspection is not None:
        inspection_text = str(inspection.get("text") or "")
        if inspection_text:
            yield {"type": "delta", "delta": inspection_text}
        yield {
            "type": "done",
            "answer": inspection_text,
            "text": inspection_text,
            "model": str(inspection.get("model") or "rag-inspection"),
            "context_used": bool(context),
            "stage_metadata": inspection.get("stage_metadata"),
            "inspection": inspection.get("inspection"),
            "verification": None,
        }
        return
    client = _create_client()
    prepared_messages, evidence_text = _prepare_messages(messages, context)
    verification_question = _latest_user_query(messages)
    prefer_vision = _messages_include_image(prepared_messages)
    if stage == "translation":
        selected_model = _default_model(context, prefer_vision=False).strip()
    else:
        selected_model = (model or "").strip()
        if not selected_model:
            selected_model = _default_model(context, prefer_vision=prefer_vision).strip()
    effective_temperature = 0.0 if stage == "translation" else float(temperature)

    def _run_stream(target_model: str) -> Any:
        return provider_thinking.create(
            client.chat.completions.create,
            model=target_model,
            messages=prepared_messages,
            temperature=effective_temperature,
            stream=True,
        )

    stream, selected_model = _run_chat_call_with_retries(
        client=client,
        selected_model=selected_model,
        prefer_vision=prefer_vision,
        stage=stage,
        runner=_run_stream,
    )

    full_text = ""
    # Thinking arrives as reasoning_content and is never answer text; a stream
    # that carried thinking and no answer spent its budget on thinking.
    thought = False
    if stage == "translation":
        for event in stream:
            choices = list(getattr(event, "choices", []) or [])
            if not choices:
                continue
            thought = thought or bool(provider_thinking.reasoning_text(getattr(choices[0], "delta", None)))
            raw_delta = _extract_choice_text(choices[0])
            _delta, full_text = _normalize_stream_delta(raw_delta, full_text)
        if thought and not full_text.strip():
            raise provider_thinking.ThinkingOnlyAnswer(selected_model)
        full_text = _normalize_translation_output(
            full_text,
            source_text=str((context or {}).get("transcript") or ""),
        )
        if full_text:
            yield {"type": "delta", "delta": full_text}
    else:
        for event in stream:
            choices = list(getattr(event, "choices", []) or [])
            if not choices:
                continue
            thought = thought or bool(provider_thinking.reasoning_text(getattr(choices[0], "delta", None)))
            raw_delta = _extract_choice_text(choices[0])
            delta, full_text = _normalize_stream_delta(raw_delta, full_text)
            if not delta:
                continue
            yield {"type": "delta", "delta": delta}
        if thought and not full_text.strip():
            raise provider_thinking.ThinkingOnlyAnswer(selected_model)

    # The answer is whole here. It is sent as its own event before the verifier
    # runs, so the reader can read it and ask the next question while it is
    # checked; the verdict follows as a "verification" event. The verifier used
    # to run first, and a slow one held the composer (2026-11-25). "done" stays
    # last and carries everything, for clients that read only it.
    checking = _should_run_verification(context, evidence_text)
    yield {
        "type": "answer",
        "text": full_text,
        "model": selected_model,
        "context_used": bool(context),
        "retrieval": _retrieval_payload(evidence_text, None, context),
        "checking": checking,
        # With the answer, so the workspace's [n] buttons come before the verdict.
        "sources": _cited_sources(full_text, evidence_text),
        "citations": _citations(full_text, evidence_text),
        "authorities": _authorities(full_text, evidence_text),
    }

    verification = _run_paleography_verification(
        question=verification_question,
        draft_text=full_text,
        context=context,
        evidence_text=evidence_text,
        answer_model=selected_model,
    )
    retrieval = _retrieval_payload(evidence_text, verification, context)
    if checking:
        yield {"type": "verification", "verification": verification, "retrieval": retrieval}
    appendix = _format_verification_appendix(verification) + _format_retrieval_notice(retrieval)
    if appendix:
        full_text += appendix
        yield {"type": "delta", "delta": appendix}

    duration_ms = (time.perf_counter() - started_at) * 1000
    stage_metadata = _build_stage_metadata(
        stage_name=stage,
        model_used=selected_model,
        duration_ms=duration_ms,
    )
    if stage == "translation":
        inspection_payload = _translation_inspection_payload(
            context=context,
            output_text=full_text[: max(0, len(full_text) - len(appendix))] if appendix else full_text,
            stage_metadata=stage_metadata,
        )
    else:
        inspection_payload = _chat_inspection_payload(
            context=context,
            question=verification_question,
            output_text=full_text[: max(0, len(full_text) - len(appendix))] if appendix else full_text,
            evidence_text=evidence_text,
            stage_metadata=stage_metadata,
            verification=verification,
        )
    log.info(
        "chat stream stage=%s model=%s prefer_vision=%s evidence_chars=%d verification=%s duration_ms=%.1f",
        stage,
        selected_model,
        prefer_vision,
        len(evidence_text),
        bool(verification),
        duration_ms,
    )

    yield {
        "type": "done",
        "answer": full_text[: len(full_text) - len(appendix)] if appendix else full_text,
        "text": full_text,
        "model": selected_model,
        "context_used": bool(context),
        "stage_metadata": stage_metadata,
        "inspection": inspection_payload,
        "verification": verification,
        "retrieval": retrieval,
        "sources": _cited_sources(full_text[: len(full_text) - len(appendix)] if appendix else full_text, evidence_text),
        "citations": _citations(full_text[: len(full_text) - len(appendix)] if appendix else full_text, evidence_text),
        "authorities": _authorities(full_text[: len(full_text) - len(appendix)] if appendix else full_text, evidence_text),
    }
