from __future__ import annotations

import asyncio
import base64
from collections import defaultdict
import hashlib
import io
import json
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.agents.crop_agent import decode_image_bytes
from app.agents.ocr_proofreader_agent import OcrProofreaderAgent
from app.agents.saia_ocr_agent import SaiaOCRAgent
from app.agents.segmentation_agent import run_single_segmentation
from app.core.constants import FINAL_CLASSES
from app.services.public_errors import RequestRefused, public_failure
from app.services.model_files import missing_layout
from app.routers.errors import configuration_message, provider_failure, unexpected_error
from app.db.pipeline_db import (
    claim_reserved_run,
    count_chunks,
    RESERVED_RUN_STATUS,
    TooManyReservations,
    delete_expired_reservations,
    count_entity_mentions,
    create_run,
    get_run,
    insert_ocr_benchmark_reference,
    insert_entity_mentions,
    list_chunks,
    list_entity_mentions,
    list_events,
    log_event,
    read_trace,
    reserve_run,
    table_view_for_chunks,
    table_view_for_entity_attempts,
    table_view_for_entity_candidates,
    table_view_for_entity_decisions,
    table_view_for_entity_mentions,
    table_view_for_events,
    table_view_for_ocr_backend_results,
    table_view_for_run,
    update_run_fields,
)
from app.routers.predict import _prepare_image_for_segmentation, rescale_coco_to_original
from app.schemas.agents_ocr import OCRComparisonSummary, OCRExtractAnyResponse, OCRExtractOptions, OCRExtractRequest
from app.schemas.agents_ocr import (
    FullPageLine,
    OCRExtractResponse,
    OCRRegionInput,
    OCRRegionResult,
    SaiaFullPageExtractRequest,
    SaiaFullPageExtractResponse,
    SaiaOCRLocationSuggestion,
    SaiaOCRRequest,
    SaiaOCRResponse,
)
from app.config import settings as _app_settings
from app.services.glm_ollama_ocr import (
    GlmOcrSwitchedOff,
    GlmOllamaOcrError,
    GlmOllamaOcrResult,
    build_glm_ocr_prompt,
    run_glm_ollama_ocr,
)
from app.services.glm_ollama_ocr import switched_off as glm_switched_off
from app.services.ocr_test_fixtures import get_test_ocr_fixture, get_test_ocr_override
from app.services.saia_client import SaiaConfigError
from app.services.lexicon_trust import best_fit_plausibility as _lexical_plausibility
from app.services.ocr_quality import (
    compute_quality_report,
    check_mention_recall,
    OCRQualityReport,
    EffectiveQuality,
    build_effective_quality,
    apply_uncertainty_markers,
)
from app.services.ocr_text_metrics import compute_cross_pass_stability
from app.services.ocr_quality_config import (
    CROSS_PASS_STABILITY_MIN,
    LEADING_FRAG_HARD_LIMIT,
    MAX_OCR_ATTEMPTS as _MAX_OCR_ATTEMPTS,
    SEAM_FRAG_HARD_LIMIT,
    frag_gate_value,
)
from app.services.pipeline_hardening import (
    enforce_quality_gates,
    extract_high_recall_mentions,
    format_gate_report,
    proofreading_quality_guard,
)
from app.services.seam_strategies import (
    TilingPlan,
    default_plan_from_suggestions,
    is_noop_retry,
    plan_to_suggestions,
    select_retry_strategy,
)
from app.db.pipeline_db import (
    insert_ocr_quality_report,
    insert_ocr_attempt,
    list_ocr_attempts,
)
from app.services.language_detection import (
    _detect_language_metadata,
    _normalize_detected_language,
    _quality_language,
)
from app.services.mention_extraction import (
    _CANONICAL_WORKS,
    _PLACE_ANCHORS,
    _SALVAGE_TOKEN_RE,
    _SALVAGE_TRIGGERS,
    _TITLE_ANCHORS,
)
from app.services.mention_report import (
    _build_consolidated_report,
    _build_mention_extraction_report,
)
from app.services.trace_pipeline import (
    run_downstream_stages,
    _assign_chunk_id_for_span,
    _auto_index_run,
    _get_ocr_agent,
    _persist_deferred_authority_links,
    _record_search_decision,
    _run_authority_linking_stage,
    _run_full_page_post_ocr_pipeline,
    _run_segmented_trace_pipeline,
    _run_trace_analysis,
)

_LOGGER = logging.getLogger("archai.ocr")

router = APIRouter(tags=["ocr"])
_saia_ocr_agent_instance: SaiaOCRAgent | None = None


def _get_saia_ocr_agent() -> SaiaOCRAgent:
    global _saia_ocr_agent_instance
    if _saia_ocr_agent_instance is None:
        _saia_ocr_agent_instance = SaiaOCRAgent()
    return _saia_ocr_agent_instance


_TEXT_LABEL_INCLUDE_TOKENS = (
    "main script",
    "main text",
    "main script block",
    "variant script",
    "plain initial",
    "historiated",
    "inhabited",
    "embellished",
    "dropcapital",
    "defaultline",
)
_TEXT_LABEL_EXCLUDE_TOKENS = (
    "border",
    "column",
    "table",
    "diagram",
    "illustration",
    "graphic",
    "music",
    "zone",
    "gloss",
    "header",
    "catchword",
    "page number",
    "quire",
)

_PARTIAL_WARNING_KEYS = {
    "LOW_TEXT_QUALITY",
    "INVALID_OCR_JSON",
    "JSON_REPAIR_RETRY",
    "SCRIPT_DRIFT",
    "HALLUCINATION_SUSPECTED",
    "OCR_FAILED_ALL_MODELS",
    "PROOFREAD_FAILED",
    "PROOFREAD_EMPTY_RESULT",
    "PROOFREAD_SKIPPED_LOW_QUALITY",
    "SEGMENTATION_FAILED",
}
def _levenshtein(s: str, t: str) -> int:
    """Compute Levenshtein edit distance (no external deps)."""
    n, m = len(s), len(t)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        for j in range(1, m + 1):
            cost = 0 if s[i - 1] == t[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def _has_entity_cues(base_text: str) -> bool:
    """Return True if the text has any cues suggesting named entities exist.

    Cues: trigger words, title anchors, place anchors, or any token >=8 chars
    not in stopwords.
    """
    value = str(base_text or "").lower()
    if not value.strip():
        return False
    tokens = set(_SALVAGE_TOKEN_RE.findall(value))
    # Check trigger words
    if tokens & set(_SALVAGE_TRIGGERS.keys()):
        return True
    # Check title / place anchors
    if tokens & _TITLE_ANCHORS:
        return True
    if tokens & _PLACE_ANCHORS:
        return True
    # Check canonical works (exact match only for cue detection)
    if tokens & set(_CANONICAL_WORKS.keys()):
        return True
    return False


def _is_french_family_language(value: str | None) -> bool:
    return str(value or "") in {"french", "old_french", "middle_french", "anglo_norman"}


def _is_relevant_text_label(label: str) -> bool:
    key = str(label or "").lower().strip()
    if not key:
        return False
    if any(token in key for token in _TEXT_LABEL_EXCLUDE_TOKENS):
        return False
    return any(token in key for token in _TEXT_LABEL_INCLUDE_TOKENS)


def _extract_location_suggestions(coco: dict[str, Any] | None) -> list[SaiaOCRLocationSuggestion]:
    if not isinstance(coco, dict):
        return []

    categories = coco.get("categories")
    annotations = coco.get("annotations")
    if not isinstance(categories, list) or not isinstance(annotations, list):
        return []

    category_by_id: dict[int, str] = {}
    for category in categories:
        if not isinstance(category, dict):
            continue
        try:
            category_id = int(category.get("id"))
        except Exception:
            continue
        category_name = str(category.get("name") or "").strip()
        if category_name:
            category_by_id[category_id] = category_name

    suggestions: list[SaiaOCRLocationSuggestion] = []
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        try:
            x, y, w, h = [float(bbox[idx]) for idx in range(4)]
        except Exception:
            continue
        if not all(value >= 0 for value in (w, h)):
            continue
        if w < 8 or h < 8:
            continue

        category_name = category_by_id.get(int(annotation.get("category_id") or -1), "")
        if not _is_relevant_text_label(category_name):
            continue

        region_id = str(annotation.get("id") or f"region-{len(suggestions) + 1}")
        suggestions.append(
            SaiaOCRLocationSuggestion(
                region_id=region_id,
                category=category_name,
                bbox_xywh=[x, y, w, h],
            )
        )

    suggestions.sort(key=lambda item: (item.bbox_xywh[1], item.bbox_xywh[0]))
    return suggestions[:80]


def _annotation_polygon(annotation: dict[str, Any]) -> list[list[float]] | None:
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        return None
    coords = segmentation[0] if isinstance(segmentation[0], list) else segmentation
    if not isinstance(coords, list) or len(coords) < 6 or len(coords) % 2 != 0:
        return None
    points: list[list[float]] = []
    for idx in range(0, len(coords), 2):
        try:
            points.append([float(coords[idx]), float(coords[idx + 1])])
        except Exception:
            return None
    return points or None


_TextRow = tuple[float, float, str, tuple[float, float, float, float], OCRRegionInput]


def _is_column_like_label(label: str) -> bool:
    key = str(label or "").strip().lower()
    return any(token in key for token in ("column", "mainzone", "main zone", "text zone", "main text area"))


def _bbox_overlap_ratio(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    inter_x1 = max(left[0], right[0])
    inter_y1 = max(left[1], right[1])
    inter_x2 = min(left[2], right[2])
    inter_y2 = min(left[3], right[3])
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    left_area = max(1.0, (left[2] - left[0]) * (left[3] - left[1]))
    return inter_area / left_area


def _cluster_rows_by_columns(
    text_rows: list[_TextRow],
    column_boxes: list[tuple[float, float, float, float]],
) -> list[_TextRow]:
    if not text_rows:
        return []

    assigned: dict[int, list[_TextRow]] = {index: [] for index in range(len(column_boxes))}
    overflow: list[_TextRow] = []

    for row in text_rows:
        bbox = row[3]
        center_x = (bbox[0] + bbox[2]) / 2.0
        best_index = -1
        best_score = -1.0
        for index, column_bbox in enumerate(column_boxes):
            contains_center = column_bbox[0] <= center_x <= column_bbox[2]
            overlap = _bbox_overlap_ratio(bbox, column_bbox)
            score = overlap + (0.25 if contains_center else 0.0)
            if score > best_score:
                best_score = score
                best_index = index
        if best_index >= 0 and best_score > 0.05:
            assigned[best_index].append(row)
        else:
            overflow.append(row)

    ordered_rows: list[_TextRow] = []
    for index, column_bbox in enumerate(column_boxes):
        column_rows = sorted(assigned[index], key=lambda item: (item[3][1], item[3][0]))
        ordered_rows.extend(column_rows)
    ordered_rows.extend(sorted(overflow, key=lambda item: (item[3][1], item[3][0])))
    return ordered_rows


def _cluster_rows_without_columns(text_rows: list[_TextRow]) -> list[_TextRow]:
    if not text_rows:
        return []
    sorted_rows = sorted(text_rows, key=lambda item: ((item[3][0] + item[3][2]) / 2.0, item[3][1]))
    page_width = max((row[3][2] for row in sorted_rows), default=0.0) - min((row[3][0] for row in sorted_rows), default=0.0)
    merge_gap = max(80.0, page_width * 0.08)
    columns: list[dict[str, Any]] = []
    for row in sorted_rows:
        bbox = row[3]
        center_x = (bbox[0] + bbox[2]) / 2.0
        matched = None
        matched_distance = None
        for column in columns:
            overlap = min(bbox[2], column["x2"]) - max(bbox[0], column["x1"])
            if overlap > 0:
                distance = abs(center_x - column["center_x"])
            else:
                distance = max(bbox[0] - column["x2"], column["x1"] - bbox[2], 0.0)
            if distance <= merge_gap and (matched_distance is None or distance < matched_distance):
                matched = column
                matched_distance = distance
        if matched is None:
            columns.append({
                "x1": bbox[0],
                "x2": bbox[2],
                "center_x": center_x,
                "rows": [row],
            })
            continue
        matched["rows"].append(row)
        matched["x1"] = min(matched["x1"], bbox[0])
        matched["x2"] = max(matched["x2"], bbox[2])
        matched["center_x"] = sum((item[3][0] + item[3][2]) / 2.0 for item in matched["rows"]) / len(matched["rows"])

    columns.sort(key=lambda column: column["x1"])
    ordered_rows: list[_TextRow] = []
    for column in columns:
        ordered_rows.extend(sorted(column["rows"], key=lambda item: (item[3][1], item[3][0])))
    return ordered_rows


def _collect_text_rows(
    coco: dict[str, Any] | None,
) -> tuple[list[_TextRow], list[tuple[float, float, float, float]]]:
    """Text-bearing detections and the column (main zone) boxes of a COCO page."""
    if not isinstance(coco, dict):
        return [], []

    categories = coco.get("categories")
    annotations = coco.get("annotations")
    if not isinstance(categories, list) or not isinstance(annotations, list):
        return [], []

    category_by_id: dict[int, str] = {}
    for category in categories:
        if not isinstance(category, dict):
            continue
        try:
            category_id = int(category.get("id"))
        except Exception:
            continue
        category_name = str(category.get("name") or "").strip()
        if category_name:
            category_by_id[category_id] = category_name

    rows: list[_TextRow] = []
    column_boxes: list[tuple[float, float, float, float]] = []
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        try:
            x, y, w, h = [float(bbox[idx]) for idx in range(4)]
        except Exception:
            continue
        if w < 8 or h < 8:
            continue

        category_name = category_by_id.get(int(annotation.get("category_id") or -1), "")
        bbox_xyxy = (x, y, x + w, y + h)
        if _is_column_like_label(category_name):
            column_boxes.append(bbox_xyxy)
            continue
        if not _is_relevant_text_label(category_name):
            continue

        polygon = _annotation_polygon(annotation)
        region = OCRRegionInput(
            region_id=str(annotation.get("id") or f"region-{len(rows) + 1}"),
            bbox_xyxy=[x, y, x + w, y + h],
            polygon=polygon,
            label=category_name or None,
            reading_order=len(rows),
        )
        rows.append((y, x, category_name, bbox_xyxy, region))

    preferred_rows = [
        item for item in rows
        if any(token in item[2].lower() for token in ("line", "main script", "variant script"))
    ]
    column_boxes.sort(key=lambda item: (item[0], item[1]))
    return preferred_rows or rows, column_boxes


def _ordered_regions(
    rows: list[_TextRow],
    column_boxes: list[tuple[float, float, float, float]],
) -> list[OCRRegionInput]:
    ordered = _cluster_rows_by_columns(rows, column_boxes) if column_boxes else _cluster_rows_without_columns(rows)
    return [
        region.model_copy(update={"reading_order": idx})
        for idx, (_y, _x, _label, _bbox, region) in enumerate(ordered)
    ]


def _extract_segmented_regions(coco: dict[str, Any] | None) -> list[OCRRegionInput]:
    rows, column_boxes = _collect_text_rows(coco)
    return _ordered_regions(rows, column_boxes)


# Text detected outside every column box - a library watermark, marginal line
# numbers, a folio number, a pencil note, the edge of the facing page - is kept
# out of the body only while it is a minority of the page's rows. On nine of ten
# real pages it was 0-30% of the rows, none of it the page's own text. On the
# tenth a strip of the facing page shows, its column undetected: 60%. That looks
# the same as a two-page spread with one column missed, whose rows ARE body text,
# so above this share the columns are taken to be incomplete and the old order
# is kept.
_MAX_OUTSIDE_SHARE = 1 / 3
# A row belongs to a column when its centre lies inside the column box grown by
# this share of the box's size. The ordering heuristic above is laxer on purpose -
# any row under a column's x-span joins it - which is how the library watermark at
# the foot of a page used to become that column's last line.
_COLUMN_MARGIN = 0.02


def _row_in_columns(row: _TextRow, column_boxes: list[tuple[float, float, float, float]]) -> bool:
    x1, y1, x2, y2 = row[3]
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    for cx1, cy1, cx2, cy2 in column_boxes:
        margin_x, margin_y = _COLUMN_MARGIN * (cx2 - cx1), _COLUMN_MARGIN * (cy2 - cy1)
        if cx1 - margin_x <= center_x <= cx2 + margin_x and cy1 - margin_y <= center_y <= cy2 + margin_y:
            return True
    return False


def _segmented_region_lanes(
    coco: dict[str, Any] | None,
) -> tuple[list[OCRRegionInput], list[OCRRegionInput]]:
    """Body regions in reading order, and text regions outside every column.

    Without column boxes, or when the rows outside them are too many to be page
    furniture, everything stays in the body in the legacy order.
    """
    rows, column_boxes = _collect_text_rows(coco)
    if not column_boxes:
        return _ordered_regions(rows, column_boxes), []
    inside = [row for row in rows if _row_in_columns(row, column_boxes)]
    outside = [row for row in rows if not _row_in_columns(row, column_boxes)]
    if not outside or len(outside) > _MAX_OUTSIDE_SHARE * len(rows):
        return _ordered_regions(rows, column_boxes), []
    by_position = sorted(outside, key=lambda item: (item[3][1], item[3][0]))
    return (
        _ordered_regions(inside, column_boxes),
        [row[4].model_copy(update={"reading_order": idx}) for idx, row in enumerate(by_position)],
    )


def _regions_from_location_suggestions(suggestions: list[SaiaOCRLocationSuggestion]) -> list[OCRRegionInput]:
    regions: list[OCRRegionInput] = []
    for idx, suggestion in enumerate(suggestions):
        bbox = list(getattr(suggestion, "bbox_xywh", []) or [])
        if len(bbox) < 4:
            continue
        x, y, w, h = [float(item) for item in bbox[:4]]
        regions.append(
            OCRRegionInput(
                region_id=suggestion.region_id or f"region-{idx + 1}",
                bbox_xyxy=[x, y, x + w, y + h],
                label=suggestion.category,
                reading_order=idx,
            )
        )
    return regions


# Ultralytics picks an image loader by file extension. The upload used to be
# written as "ocr_full_page_input", with none, and _prepare_image_for_segmentation
# passes an RGB image within its size limits through untouched - so the detector
# raised "No images or videos found" on every such page and the route fell back to
# OCR without layout. Measured: 9 of 10 real manuscript pages, every RGB upload.
_SEGMENTATION_SUFFIXES = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "TIFF": ".tif", "BMP": ".bmp", "WEBP": ".webp"}


def _write_segmentation_input(directory: Path, image_bytes: bytes) -> Path:
    """Write an upload where the layout detector can read it: with a matching suffix."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            suffix = _SEGMENTATION_SUFFIXES.get(str(image.format or "").upper())
            path = directory / f"ocr_full_page_input{suffix or '.png'}"
            if suffix is None:
                # A format the detector cannot load by extension is re-encoded.
                image.convert("RGB").save(path, format="PNG")
                return path
    except (OSError, ValueError):
        # Not an image: _prepare_image_for_segmentation rejects it with a 422.
        path = directory / "ocr_full_page_input"
    path.write_bytes(image_bytes)
    return path


def _segment_page(image_bytes: bytes) -> dict[str, Any]:
    """Run the layout models on an uploaded page; the COCO is in original pixels."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        source_path = _write_segmentation_input(Path(tmp_dir), image_bytes)
        prepared = _prepare_image_for_segmentation(str(source_path))
        coco, _stats = run_single_segmentation(
            prepared.path,
            confidence=0.25,
            iou=0.3,
            selected_classes=FINAL_CLASSES,
            annotated_output_path=str(Path(tmp_dir) / "annotated.jpg"),
        )
    # Crops downstream are taken from the original bytes, so bring the geometry
    # back out of the downscaled segmentation space.
    return rescale_coco_to_original(coco, prepared.scale)


def _run_segmentation_for_suggestions(image_bytes: bytes) -> list[SaiaOCRLocationSuggestion]:
    return _extract_location_suggestions(_segment_page(image_bytes))


def _run_segmentation_for_regions(image_bytes: bytes) -> list[OCRRegionInput]:
    return _extract_segmented_regions(_segment_page(image_bytes))


def _resolve_full_page_status(*, text: str, confidence: float | None, warnings: list[str]) -> str:
    if not str(text or "").strip():
        return "EMPTY"

    upper_warnings = {str(item).upper() for item in warnings}
    if any(key in upper_warnings for key in _PARTIAL_WARNING_KEYS):
        return "PARTIAL"

    if confidence is not None and confidence < 0.4:
        return "PARTIAL"

    return "FULL"


def _latest_completed_stage(events: list[dict[str, Any]]) -> str | None:
    for item in reversed(events):
        if str(item.get("event") or "").upper() == "END":
            return str(item.get("stage") or "")
    return None


def _build_trace_snapshot(run_id: str) -> dict[str, Any] | None:
    # One connection for the whole snapshot (pipeline_db.read_trace); it was six per tick (audit DB-03).
    trace = read_trace(run_id, preview_limit=20)
    if trace is None:
        return None
    events = trace["events"]
    return {
        "run_id": run_id,
        "run": trace["run"],
        "events": events,
        "latest_completed_stage": _latest_completed_stage(events),
        "chunks_count": trace["chunks_count"],
        "mentions_count": trace["mentions_count"],
        "chunks_preview": trace["chunks_preview"],
        "top_mentions": trace["mentions_preview"],
    }


def _map_extract_script_hint_to_full_page(value: str | None) -> str:
    hint = str(value or "unknown").strip().lower()
    if hint == "latin_medieval":
        return "latin"
    if hint in {"latin", "greek", "cyrillic", "mixed", "unknown"}:
        return hint
    return "unknown"


def _strip_uncertainty_markers(text: str) -> str:
    return (
        str(text or "")
        .replace("[…]", "")
        .replace("[...]", "")
        .replace("…", "")
        .replace("?", "")
    )


def _strip_uncertainty_lines(lines: list[str], *, strip_markers: bool = True) -> list[str]:
    """Lines with runs of spaces collapsed and empty lines dropped; uncertainty marks removed unless told not to."""
    cleaned: list[str] = []
    for line in lines:
        value = re.sub(r"\s{2,}", " ", _strip_uncertainty_markers(line) if strip_markers else line).strip()
        if value:
            cleaned.append(value)
    return cleaned


def _build_segmented_extract_request(
    payload: SaiaFullPageExtractRequest,
    regions: list[OCRRegionInput],
) -> OCRExtractRequest:
    effective_language_hint = str(
        payload.language_hint
        or (payload.metadata.language if payload.metadata and payload.metadata.language else "unknown")
    )
    return OCRExtractRequest(
        image_id=payload.image_id,
        page_id=payload.page_id,
        image_b64=payload.image_b64,
        regions=regions,
        mode="full",
        options=OCRExtractOptions(
            language_hint=effective_language_hint,
            apply_proofread=payload.apply_proofread,
            backend=payload.ocr_backend,
            compare_backends=list(payload.compare_backends),
        ),
        metadata=payload.metadata,
        benchmark_text=payload.benchmark_text,
        benchmark_source=payload.benchmark_source,
    )


def _full_page_png_b64(image_bytes: bytes) -> str:
    """The whole page as an RGB PNG, base64-encoded.

    Named _build_masked_text_page_b64 and given the regions, it never masked
    anything: GLM gets the unmodified page (audit OCR-012). Whether masking
    non-text regions helps has not been measured.
    """
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as source:
        buffer = io.BytesIO()
        source.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _glm_region_bbox(region: OCRRegionInput) -> tuple[float, float, float, float] | None:
    if region.bbox_xyxy and len(region.bbox_xyxy) >= 4:
        x1, y1, x2, y2 = [float(value) for value in region.bbox_xyxy[:4]]
        return (x1, y1, x2, y2)
    if region.polygon:
        xs = [float(point[0]) for point in region.polygon]
        ys = [float(point[1]) for point in region.polygon]
        if xs and ys:
            return (min(xs), min(ys), max(xs), max(ys))
    return None


def _group_regions_for_glm_blocks(regions: list[OCRRegionInput]) -> list[list[OCRRegionInput]]:
    annotated: list[tuple[int, float, float, float, float, OCRRegionInput]] = []
    for index, region in enumerate(regions):
        bbox = _glm_region_bbox(region)
        if bbox is None:
            continue
        order = int(region.reading_order if region.reading_order is not None else index)
        annotated.append((order, bbox[0], bbox[1], bbox[2], bbox[3], region))
    if not annotated:
        return []

    groups: list[dict[str, Any]] = []
    for row in sorted(annotated, key=lambda item: (item[1], item[0])):
        _order, x1, _y1, x2, _y2, region = row
        center_x = (x1 + x2) / 2.0
        matched: dict[str, Any] | None = None
        best_score = (-1.0, -1.0)
        for group in groups:
            overlap = max(0.0, min(x2, group["x2"]) - max(x1, group["x1"]))
            contains = group["x1"] <= center_x <= group["x2"]
            distance = abs(center_x - group["center_x"])
            width_ref = max(1.0, x2 - x1, group["x2"] - group["x1"])
            near = distance <= width_ref * 0.75
            if not contains and overlap <= 0.0 and not near:
                continue
            score = (1.0 if contains else 0.0, overlap - distance * 0.01)
            if score > best_score:
                matched = group
                best_score = score
        if matched is None:
            groups.append({"x1": x1, "x2": x2, "center_x": center_x, "regions": [region]})
            continue
        matched["x1"] = min(matched["x1"], x1)
        matched["x2"] = max(matched["x2"], x2)
        matched["center_x"] = (matched["x1"] + matched["x2"]) / 2.0
        matched["regions"].append(region)

    ordered_groups = sorted(groups, key=lambda item: item["x1"])
    return [
        sorted(
            list(group["regions"]),
            key=lambda region: (
                int(region.reading_order if region.reading_order is not None else 10**9),
                (_glm_region_bbox(region) or (0.0, 0.0, 0.0, 0.0))[1],
                (_glm_region_bbox(region) or (0.0, 0.0, 0.0, 0.0))[0],
            ),
        )
        for group in ordered_groups
    ]


def _build_glm_block_images(image_bytes: bytes, regions: list[OCRRegionInput]) -> list[dict[str, Any]]:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as source:
        base = source.convert("RGB")
    width, height = base.size
    region_groups = _group_regions_for_glm_blocks(regions)
    if not region_groups:
        return [{"region_id": "__glm_full_page__", "image_b64": _full_page_png_b64(image_bytes), "mode": "full_page"}]

    blocks: list[dict[str, Any]] = []
    for index, group in enumerate(region_groups):
        boxes = [_glm_region_bbox(region) for region in group]
        valid_boxes = [bbox for bbox in boxes if bbox is not None]
        if not valid_boxes:
            continue
        x1 = min(bbox[0] for bbox in valid_boxes)
        y1 = min(bbox[1] for bbox in valid_boxes)
        x2 = max(bbox[2] for bbox in valid_boxes)
        y2 = max(bbox[3] for bbox in valid_boxes)
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        pad_x = max(24, int(round(box_w * 0.05)))
        pad_y = max(24, int(round(box_h * 0.08)))
        crop_box = (
            max(0, int(round(x1 - pad_x))),
            max(0, int(round(y1 - pad_y))),
            min(width, int(round(x2 + pad_x))),
            min(height, int(round(y2 + pad_y))),
        )
        buffer = io.BytesIO()
        base.crop(crop_box).save(buffer, format="PNG")
        blocks.append(
            {
                "region_id": f"__glm_block_{index + 1}__",
                "image_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "mode": "column_block" if len(region_groups) > 1 else "page_block",
                "bbox_xyxy": list(crop_box),
            }
        )
    return blocks or [{"region_id": "__glm_full_page__", "image_b64": _full_page_png_b64(image_bytes), "mode": "full_page"}]


def _run_glmocr_full_page_summary(
    payload: SaiaFullPageExtractRequest,
    image_bytes: bytes,
    regions: list[OCRRegionInput],
    *,
    selected: bool,
) -> OCRComparisonSummary:
    from app.services.ocr_backends import GlmOcrBackend, OCRBackendError, OCRRecognitionMetadata

    try:
        backend = GlmOcrBackend()
        block_results: list[Any] = []
        warnings: list[str] = []
        for block in _build_glm_block_images(image_bytes, regions):
            result = backend.recognize(
                block["image_b64"],
                OCRRecognitionMetadata(
                    page_id=payload.page_id,
                    image_id=payload.image_id,
                    region_id=str(block["region_id"]),
                    label=str(block.get("mode") or "glm_block"),
                    bbox_xyxy=list(block.get("bbox_xyxy") or []) or None,
                    language_hint=payload.language_hint or (payload.metadata.language if payload.metadata else None),
                    script_hint_seed=payload.script_hint_seed,
                    year=payload.metadata.year if payload.metadata else None,
                    place_or_origin=payload.metadata.place_or_origin if payload.metadata else None,
                    script_family=payload.metadata.script_family if payload.metadata else None,
                    document_type=payload.metadata.document_type if payload.metadata else None,
                    notes=payload.metadata.notes if payload.metadata else None,
                ),
            )
            block_results.append((block, result))
        raw_text = "\n".join(str(result.text or "").strip() for _block, result in block_results if str(result.text or "").strip()).strip()
        text_value = _strip_uncertainty_markers(raw_text)
        lines_value = _strip_uncertainty_lines(text_value.splitlines())
        text_value = "\n".join(lines_value).strip()
        if not text_value:
            warnings.append("EMPTY_TEXT")
        if len(block_results) > 1:
            warnings.append(f"GLM_BLOCKS:{len(block_results)}")
        notes = ["experimental document-level OCR; using original page/column crops rather than line crops"]
        for block, _result in block_results:
            notes.append(f"{block['region_id']}:{block['mode']}")
        return OCRComparisonSummary(
            backend_name="glmocr",
            model_name="GLM-OCR-0.9B",
            selected=selected,
            text=text_value,
            lines=lines_value,
            confidence=None,
            warnings=warnings,
            language_hint=payload.language_hint or (payload.metadata.language if payload.metadata else None),
            script_family=payload.metadata.script_family if payload.metadata else None,
            notes=notes,
        )
    except OCRBackendError as exc:
        return OCRComparisonSummary(
            backend_name="glmocr",
            model_name="GLM-OCR-0.9B",
            selected=selected,
            text="",
            lines=[],
            confidence=0.0,
            warnings=[public_failure("GLM-OCR", exc, logger=_LOGGER)],
            language_hint=payload.language_hint or (payload.metadata.language if payload.metadata else None),
            script_family=payload.metadata.script_family if payload.metadata else None,
            notes=["experimental document-level OCR"],
        )


def _full_page_response_from_comparison_summary(
    summary: OCRComparisonSummary,
    payload: SaiaFullPageExtractRequest,
) -> SaiaFullPageExtractResponse:
    text_value = str(summary.text or "").strip()
    lines_value = [line for line in summary.lines if str(line or "").strip()]
    if not text_value and lines_value:
        text_value = "\n".join(lines_value).strip()
    detected_language, language_confidence = _detect_language_metadata(text_value)
    if detected_language == "unknown" and payload.language_hint:
        detected_language = _normalize_detected_language(str(payload.language_hint))
    return SaiaFullPageExtractResponse(
        status=_resolve_full_page_status(text=text_value, confidence=summary.confidence, warnings=list(summary.warnings)),  # type: ignore[arg-type]
        model_used=summary.model_name,
        fallbacks_used=[],
        detected_language=_normalize_detected_language(detected_language),
        language_confidence=language_confidence,
        script_hint=_map_extract_script_hint_to_full_page(payload.script_hint_seed),  # type: ignore[arg-type]
        confidence=summary.confidence,
        warnings=list(summary.warnings),
        lines=lines_value,
        text=text_value,
        fallbacks=[],
        comparison_runs=[summary],
    )


def _full_page_response_from_glm_ollama_result(
    result: GlmOllamaOcrResult,
    payload: SaiaFullPageExtractRequest,
) -> SaiaFullPageExtractResponse:
    warnings = list(result.warnings)
    if payload.compare_backends:
        warnings.append("COMPARE_BACKENDS_IGNORED")
    fallbacks_used = [
        warning.split(":", 1)[1]
        for warning in warnings
        if warning.startswith("OCR_VARIANT_FALLBACK:")
    ]
    if result.attempts_used > 1:
        fallbacks_used.append(f"retry_attempt:{result.attempts_used}")
    summary = OCRComparisonSummary(
        backend_name="glmocr",
        model_name=result.model_used,
        selected=True,
        text=result.text,
        lines=list(result.lines),
        confidence=None,
        warnings=warnings,
        language_hint=payload.language_hint or (payload.metadata.language if payload.metadata else None),
        script_family=payload.metadata.script_family if payload.metadata else None,
        notes=[
            f"processed_variant={result.processed_variant_name}",
            f"processed_dimensions={result.processed_width}x{result.processed_height}",
            f"processed_size_bytes={result.processed_size_bytes}",
        ],
    )
    response = _full_page_response_from_comparison_summary(summary, payload)
    return response.model_copy(
        update={
            "fallbacks_used": fallbacks_used,
            "warnings": warnings,
            "original_image_size_bytes": result.original_size_bytes,
            "original_image_width": result.original_width,
            "original_image_height": result.original_height,
            "processed_image_size_bytes": result.processed_size_bytes,
            "processed_image_width": result.processed_width,
            "processed_image_height": result.processed_height,
            "preprocessing_applied": result.preprocessing_applied,
            "processed_variant_name": result.processed_variant_name,
            "ocr_attempts_used": result.attempts_used,
        }
    )


def _build_comparison_runs(result: OCRExtractResponse, requested_backend: str) -> list[OCRComparisonSummary]:
    order_map = {
        region.region_id: int(region.reading_order if region.reading_order is not None else index)
        for index, region in enumerate(result.regions)
    }
    selected_text = str(result.final_text or result.text or "").strip()
    selected_lines = [line for line in selected_text.splitlines() if line.strip()]
    selected_confidence = None
    if result.raw_ocr is not None:
        selected_confidence = float(result.raw_ocr.confidence)
    selected_meta = result.regions[0].raw_metadata if result.regions and result.regions[0].raw_metadata else {}

    runs: list[OCRComparisonSummary] = [
        OCRComparisonSummary(
            backend_name="kraken_family" if requested_backend == "auto" and str(result.ocr_backend or "").startswith("kraken") else str(result.ocr_backend or requested_backend or "selected"),
            model_name=result.model,
            selected=True,
            text=selected_text,
            lines=selected_lines,
            confidence=selected_confidence,
            warnings=list(result.warnings),
            language_hint=str(selected_meta.get("normalized_language_hint") or selected_meta.get("language_hint") or "") or None,
            script_family=str(selected_meta.get("script_family") or "") or None,
            notes=[str(item) for item in list(selected_meta.get("notes") or []) if str(item).strip()],
        )
    ]

    grouped: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for item in result.comparison_results:
        if item.selected:
            continue
        grouped[(item.backend_name, item.model_name)].append(item)

    for (backend_name, model_name), items in grouped.items():
        ordered_items = sorted(items, key=lambda item: order_map.get(item.region_id, 10**9))
        text_value = "\n".join(str(item.text or "").strip() for item in ordered_items if str(item.text or "").strip()).strip()
        lines_value = [line for line in text_value.splitlines() if line.strip()]
        warnings = [
            str(item.raw_metadata.get("error"))
            for item in ordered_items
            if item.raw_metadata and item.raw_metadata.get("error")
        ]
        first_meta = next((item.raw_metadata for item in ordered_items if item.raw_metadata), {}) or {}
        confidence_values = [float(item.confidence) for item in ordered_items if item.confidence is not None]
        confidence = (sum(confidence_values) / len(confidence_values)) if confidence_values else None
        runs.append(
            OCRComparisonSummary(
                backend_name=backend_name,
                model_name=model_name,
                selected=False,
                text=text_value,
                lines=lines_value,
                confidence=confidence,
                warnings=warnings,
                language_hint=str(first_meta.get("normalized_language_hint") or first_meta.get("language_hint") or "") or None,
                script_family=str(first_meta.get("script_family") or "") or None,
                notes=[str(item) for item in list(first_meta.get("notes") or []) if str(item).strip()],
            )
        )
    return runs


def _full_page_response_from_extract(result: OCRExtractResponse) -> SaiaFullPageExtractResponse:
    """The full-page response for the segmented (line-by-line Kraken) route.

    Nothing on this route inserts uncertainty marks, so "?", "…" and "[…]" in
    the text are what the recogniser read - a question mark is punctuation of
    the manuscript. They used to be stripped here, as on the SAIA tile path that
    does insert marks, which deleted every genuine question mark.
    """
    text_value = str(result.final_text or result.text or "")
    lines_value = _strip_uncertainty_lines([line for line in text_value.splitlines() if line.strip()], strip_markers=False)
    text_value = "\n".join(lines_value).strip()
    detected_language, language_confidence = _detect_language_metadata(text_value)
    confidence_value = None
    if result.raw_ocr is not None:
        confidence_value = float(result.raw_ocr.confidence)
    elif result.regions:
        region_conf = [float(region.confidence) for region in result.regions if region.confidence is not None]
        confidence_value = (sum(region_conf) / len(region_conf)) if region_conf else None

    warnings = list(dict.fromkeys(result.warnings))
    return SaiaFullPageExtractResponse(
        status=_resolve_full_page_status(text=text_value, confidence=confidence_value, warnings=warnings),  # type: ignore[arg-type]
        model_used=result.model,
        fallbacks_used=list(result.fallbacksUsed),
        detected_language=_normalize_detected_language(detected_language),
        language_confidence=language_confidence,
        script_hint=_map_extract_script_hint_to_full_page(result.script_hint),  # type: ignore[arg-type]
        confidence=confidence_value,
        warnings=warnings,
        lines=lines_value,
        text=text_value,
        fallbacks=[],
        comparison_runs=[],
    )


@router.post("/ocr/extract", response_model=OCRExtractAnyResponse)
async def ocr_extract(
    payload: OCRExtractRequest,
    mode: str | None = Query(default=None, pattern="^(full|simple)$"),
) -> OCRExtractAnyResponse:
    effective_payload = payload
    if mode in {"full", "simple"} and payload.mode != mode:
        effective_payload = payload.model_copy(update={"mode": mode})
    try:
        # OcrAgent.run is synchronous - model calls and image work - so it
        # runs in a worker thread, not on the event loop (audit OCR-004).
        return await asyncio.to_thread(_get_ocr_agent().run, effective_payload)
    except RequestRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SaiaConfigError as exc:
        # The reader's sentence; the settings to set go to the log, once per failure streak.
        raise HTTPException(status_code=422, detail=configuration_message(exc, provider="OCR provider")) from exc
    except Exception as exc:
        # OCRAgentError included: it quotes the provider's error.
        unexpected_error(exc, what="OCR extraction", provider="OCR provider")


@router.post("/ocr/saia", response_model=SaiaOCRResponse)
async def ocr_saia(payload: SaiaOCRRequest) -> SaiaOCRResponse:
    try:
        full_page_payload = SaiaFullPageExtractRequest(
            image_id=payload.image_id,
            page_id=payload.page_id,
            image_b64=payload.image_b64,
            script_hint_seed=payload.script_hint_seed,
            apply_proofread=payload.apply_proofread,
            location_suggestions=list(payload.location_suggestions),
            ocr_backend="glmocr",
        )
        response = await ocr_extract_full_page(full_page_payload)
        return SaiaOCRResponse(
            status="FAIL" if response.status == "EMPTY" else response.status,
            model_used=response.model_used,
            fallbacks=[],
            fallbacks_used=list(response.fallbacks_used),
            warnings=list(response.warnings),
            lines=list(response.lines),
            text=response.text,
            script_hint=response.script_hint,
            detected_language=response.detected_language,
            confidence=float(response.confidence or 0.0),
            raw_json={
                "status": response.status,
                "model_used": response.model_used,
                "warnings": list(response.warnings),
                "lines": list(response.lines),
                "text": response.text,
                "script_hint": response.script_hint,
                "detected_language": response.detected_language,
                "confidence": response.confidence,
                "processed_image_size_bytes": response.processed_image_size_bytes,
                "processed_image_width": response.processed_image_width,
                "processed_image_height": response.processed_image_height,
            },
        )
    except HTTPException:
        raise
    except RequestRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GlmOllamaOcrError as exc:
        raise _glm_failure(exc) from exc
    except Exception as exc:
        unexpected_error(exc, what="GLM-OCR", provider="OCR provider")


def _glm_failure(exc: GlmOllamaOcrError) -> HTTPException:
    """502 for a GLM-OCR failure; its text names the Ollama host, so it goes to the log."""
    if isinstance(exc, GlmOcrSwitchedOff):
        return HTTPException(status_code=503, detail="GLM-OCR is not available on this server.")
    _LOGGER.warning("GLM-OCR failed: %s", exc)
    return HTTPException(
        status_code=502,
        detail="GLM-OCR (Ollama) could not read the page. The details are in the server log.",
    )


def _trace_failure(run_id: str, exc: BaseException) -> HTTPException:
    """The traced run failed: its error stays in the run record and the log, not the response."""
    configuration = configuration_message(exc, provider="OCR provider")
    if configuration is not None:
        return HTTPException(status_code=500, detail={"run_id": run_id, "error": configuration})
    known = provider_failure(exc, provider="OCR provider")
    if known is not None:
        return HTTPException(status_code=known.status_code, detail={"run_id": run_id, "error": known.detail})
    _LOGGER.error("Traced OCR run %s failed", run_id, exc_info=exc)
    return HTTPException(
        status_code=500,
        detail={"run_id": run_id, "error": "The OCR run failed on the server. The details are in the server log."},
    )


def _no_second_reader(fallback_warnings: list[str]) -> HTTPException:
    """What a reader is told when the segmented engine did not read the page and GLM-OCR is switched off.

    The page used to go to GLM-OCR in each of these cases. On a server that
    leaves GLM-OCR out (an empty GLMOCR_OLLAMA_HOST) there is no second
    reader, and the reason the first one gave is the answer.
    """
    reason = fallback_warnings[-1].removeprefix("OCR_ENGINE_FALLBACK:") if fallback_warnings else ""
    if reason in {"no_text_regions", "no_text"}:
        return HTTPException(status_code=422, detail="No text was found on this page.")
    if reason == "segmented_not_installed":
        return HTTPException(status_code=503, detail="This server cannot read pages: its page reader is not installed.")
    if reason.startswith("segmented_failed"):
        return HTTPException(
            status_code=502, detail="The page could not be read: the page reader failed on it. The details are in the server log."
        )
    return HTTPException(status_code=503, detail="GLM-OCR is not available on this server.")


class _SegmentedPageUnread(Exception):
    """The segmented engine read no text on a page; GLM-OCR reads it instead."""


def _full_page_engine(payload: SaiaFullPageExtractRequest) -> str:
    """"segmented" (layout, then line recognition) or "glmocr" (whole-page VLM)."""
    backend = str(payload.ocr_backend or "auto").strip().lower()
    if backend == "glmocr":
        return "glmocr"
    if backend == "auto" and str(_app_settings.full_page_ocr_engine or "").strip().lower() == "glmocr":
        return "glmocr"
    return "segmented"


def _require_readable_image(image_bytes: bytes) -> None:
    """Refuse bytes PIL cannot identify (a PDF, a text file) with 422, and an image over OCR_MAX_DECODE_PIXELS with 413.

    They used to go through segmentation, fail there, fall back to GLM-OCR and
    come back as 502 "Unreadable image payload." - reported as an upstream
    failure though the input was at fault. Only the header is read.
    """
    from PIL import Image, UnidentifiedImageError

    from app.services.image_limits import too_many_pixels

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            refusal = too_many_pixels(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The uploaded file is not an image the server can read. Use PNG, JPEG or TIFF.") from exc
    if refusal is not None:
        raise HTTPException(status_code=413, detail=refusal)


def _upright_page_bytes(image_bytes: bytes) -> bytes:
    """Apply an EXIF orientation, so layout boxes and line crops share one frame.

    OpenCV, which loads the page for the layout models, honours the tag; PIL,
    which cuts the crops, does not. A rotated phone photo would otherwise be
    segmented upright and cropped sideways.
    """
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.getexif().get(0x0112, 1) in (0, 1):
                return image_bytes
            upright = ImageOps.exif_transpose(image)
            buffer = io.BytesIO()
            upright.save(buffer, format="PNG")
            return buffer.getvalue()
    except (OSError, ValueError):
        return image_bytes


def _secondary_lines(result: OCRExtractAnyResponse) -> list[str]:
    if not isinstance(result, OCRExtractResponse):
        return []
    return _strip_uncertainty_lines(str(result.final_text or result.text or "").splitlines(), strip_markers=False)


def _full_page_lines(regions: list[OCRRegionResult], text: str | None, *, lane: str) -> list[FullPageLine]:
    """*regions* as response lines, each tied to its span of *text* when *text* is given.

    A region's text is cleaned as the response text is (runs of spaces
    collapsed, empty lines dropped) and found in *text* from where the previous
    region ended, so ``text[char_start:char_end]`` is the region's text. A
    region not found verbatim (a proofread rewrote it) gets no offsets.
    """
    lines: list[FullPageLine] = []
    cursor = 0
    for index, region in enumerate(regions):
        cleaned = "\n".join(_strip_uncertainty_lines(str(region.text or "").splitlines(), strip_markers=False))
        start: int | None = None
        end: int | None = None
        if text is not None and cleaned:
            found = text.find(cleaned, cursor)
            if found >= 0:
                start, end = found, found + len(cleaned)
                cursor = end
        lines.append(
            FullPageLine(
                region_id=region.region_id,
                lane=lane,  # type: ignore[arg-type]
                reading_order=region.reading_order if region.reading_order is not None else index,
                text=cleaned,
                char_start=start,
                char_end=end,
                bbox_xyxy=region.bbox_xyxy,
                polygon=region.polygon,
                confidence=region.confidence,
                backend_name=region.backend_name,
            )
        )
    return lines


class _LineProgressEvents:
    """Logs ``OCR_RUNNING INFO "lines <done>/<total>"`` into a run, at most every 5 lines or 1 s.

    The last line is always logged, so a follower sees the count reach the
    total. Used only when the client reserved the run to follow it.
    """

    def __init__(self, run_id: str, *, every: int = 5, min_interval: float = 1.0, clock: Any = None) -> None:
        self.run_id = run_id
        self.every = every
        self.min_interval = min_interval
        self.clock = clock or (lambda: time.monotonic())
        self._last_done = 0
        self._last_time = self.clock()

    def __call__(self, done: int, total: int) -> None:
        now = self.clock()
        if done == total or done - self._last_done >= self.every or now - self._last_time >= self.min_interval:
            log_event(self.run_id, "OCR_RUNNING", "INFO", f"lines {done}/{total}")
            self._last_done, self._last_time = done, now


def _run_segmented_full_page(
    payload: SaiaFullPageExtractRequest,
    image_bytes: bytes,
    progress: Any = None,
) -> tuple[SaiaFullPageExtractResponse, str]:
    """Read a page line by line: layout segmentation, then the OCR agent's plan.

    Returns the response and the backend that read the body. Text detected
    outside every column is read separately into ``secondary_lines``, so a
    library stamp or a folio number never lands in the middle of the text.
    """
    page_bytes = _upright_page_bytes(image_bytes)
    if page_bytes is not image_bytes:
        payload = payload.model_copy(update={"image_b64": base64.b64encode(page_bytes).decode("ascii")})
    body, outside = _segmented_region_lanes(_segment_page(page_bytes))
    if not body:
        raise _SegmentedPageUnread("no_text_regions")

    agent = _get_ocr_agent()
    body_request = _build_segmented_extract_request(payload, body)
    # Only the body lane reports progress: it is the page being read.
    result = agent.run(body_request, progress=progress) if progress is not None else agent.run(body_request)
    if not isinstance(result, OCRExtractResponse) or not str(result.final_text or result.text or "").strip():
        raise _SegmentedPageUnread("no_text")
    backend = str(result.ocr_backend or payload.ocr_backend or "auto")

    warnings: list[str] = []
    secondary: list[str] = []
    secondary_regions: list[OCRRegionResult] = []
    if outside:
        # Pinned to the body's backend, so both lanes are read by one model.
        pinned = payload.model_copy(update={"ocr_backend": backend, "compare_backends": []})
        try:
            secondary_result = agent.run(_build_segmented_extract_request(pinned, outside))
            secondary = _secondary_lines(secondary_result)
            if isinstance(secondary_result, OCRExtractResponse):
                secondary_regions = list(secondary_result.regions)
        except Exception as exc:
            warnings.append(f"SECONDARY_TEXT_FAILED:{public_failure('The second reading', exc, logger=_LOGGER)}")

    from PIL import Image

    with Image.open(io.BytesIO(page_bytes)) as image:
        width, height = image.size
    response = _full_page_response_from_extract(result)
    return (
        response.model_copy(
            update={
                "ocr_engine": "segmented",
                "warnings": list(dict.fromkeys([*response.warnings, *warnings])),
                "secondary_lines": secondary,
                "line_regions": [
                    *_full_page_lines(result.regions, response.text, lane="body"),
                    *_full_page_lines(secondary_regions, None, lane="secondary"),
                ],
                "comparison_runs": _build_comparison_runs(result, str(payload.ocr_backend or "auto")),
                "original_image_size_bytes": len(image_bytes),
                "original_image_width": width,
                "original_image_height": height,
            }
        ),
        backend,
    )


async def _run_glm_full_page(
    payload: SaiaFullPageExtractRequest,
    image_bytes: bytes,
) -> SaiaFullPageExtractResponse:
    try:
        result = get_test_ocr_override(image_bytes)
        if result is None:
            glm_prompt = build_glm_ocr_prompt(
                language_hint=payload.language_hint,
                script_hint_seed=payload.script_hint_seed,
                metadata=payload.metadata,
            )
            result = await asyncio.to_thread(
                run_glm_ollama_ocr,
                image_bytes,
                image_ref=(
                    str(payload.page_id or "").strip()
                    or str(payload.image_id or "").strip()
                    or str(payload.document_id or "").strip()
                    or "inline:image_b64"
                ),
                prompt=glm_prompt,
            )
    except RequestRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GlmOllamaOcrError as exc:
        raise _glm_failure(exc) from exc
    except Exception as exc:
        unexpected_error(exc, what="Full-page OCR", provider="OCR provider")
    response = _full_page_response_from_glm_ollama_result(result, payload)
    return response.model_copy(update={"ocr_engine": "glmocr"})


@router.post("/ocr/runs", status_code=201)
async def ocr_reserve_run() -> dict[str, str]:
    """Reserve a run for one /ocr/extract_full_page request (its ``run_id`` field).

    The request then logs its trace into this run from the start, so the client
    can open /ocr/trace/stream/{run_id} before sending it. A reserved run can be
    used once.
    """
    return {"run_id": await asyncio.to_thread(_reserve_bounded_run)}


def _reservation_cutoff() -> str:
    from datetime import datetime, timedelta, timezone

    ttl = max(1, int(_app_settings.ocr_run_reservation_ttl_seconds))
    return (datetime.now(timezone.utc) - timedelta(seconds=ttl)).isoformat()


def _reserve_bounded_run() -> str:
    """Reserve a run, after deleting expired reservations, unless too many are waiting."""
    delete_expired_reservations(created_before=_reservation_cutoff())
    cap = max(1, int(_app_settings.ocr_run_reservation_max_live))
    try:
        return reserve_run(max_live=cap)
    except TooManyReservations as exc:
        minutes = max(1, int(_app_settings.ocr_run_reservation_ttl_seconds) // 60)
        raise HTTPException(
            status_code=429,
            detail=(
                f"Too many reserved runs are waiting to be used ({exc.waiting}). Use one, or try again once "
                f"unused reservations expire ({minutes} minutes after they were made)."
            ),
        ) from exc


@router.post("/ocr/extract_full_page", response_model=SaiaFullPageExtractResponse)
async def ocr_extract_full_page(payload: SaiaFullPageExtractRequest) -> SaiaFullPageExtractResponse:
    try:
        image_bytes = decode_image_bytes(payload.image_b64 or "")
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid image_b64 payload: not base64, or not an image.") from exc
    run_id = await asyncio.to_thread(_claim_client_run, payload, image_bytes) if payload.run_id else None
    try:
        return await _extract_full_page(payload, image_bytes, run_id)
    except Exception as exc:
        if run_id is not None:
            # The client is following this run: it must end, not stay RUNNING.
            # (A post-OCR failure is caught below and has marked it FAILED already.)
            detail = exc.detail if isinstance(exc, HTTPException) else public_failure("Full-page OCR", exc, logger=_LOGGER)
            await asyncio.to_thread(_fail_run, run_id, f"Full-page OCR failed: {detail}")
        raise


def _claim_client_run(payload: SaiaFullPageExtractRequest, image_bytes: bytes) -> str:
    """Start the run the client reserved (POST /ocr/runs) for this request, or refuse."""
    run_id = str(payload.run_id or "").strip()
    asset_ref = (
        str(payload.page_id or "").strip()
        or str(payload.image_id or "").strip()
        or str(payload.document_id or "").strip()
        or "inline:image_b64"
    )
    outcome = claim_reserved_run(
        run_id, asset_ref=asset_ref, asset_sha256=hashlib.sha256(image_bytes).hexdigest(), not_before=_reservation_cutoff()
    )
    if outcome == "expired":
        minutes = max(1, int(_app_settings.ocr_run_reservation_ttl_seconds) // 60)
        raise HTTPException(
            status_code=410,
            detail=f"run_id {run_id!r} expired: a reservation lasts {minutes} minutes. Reserve a new one with POST /ocr/runs.",
        )
    if outcome == "unknown":
        raise HTTPException(status_code=404, detail=f"Unknown run_id {run_id!r}: reserve one with POST /ocr/runs.")
    if outcome == "used":
        raise HTTPException(
            status_code=409, detail=f"run_id {run_id!r} was not reserved or is already used; reserve a new one with POST /ocr/runs."
        )
    log_event(run_id, "RECEIVED", "START", "Full-page OCR request received.")
    log_event(run_id, "OCR_RUNNING", "START", "Full-page OCR running.")
    return run_id


def _fail_run(run_id: str, error: str) -> None:
    update_run_fields(run_id, status="FAILED", current_stage="FAILED", error=error)
    log_event(run_id, "FAILED", "ERROR", error)


async def _extract_full_page(
    payload: SaiaFullPageExtractRequest, image_bytes: bytes, run_id: str | None
) -> SaiaFullPageExtractResponse:
    fixture = get_test_ocr_fixture(image_bytes)
    if fixture is None:
        _require_readable_image(image_bytes)
    if fixture is not None and fixture.wait_seconds > 0:
        await asyncio.sleep(float(fixture.wait_seconds))

    response: SaiaFullPageExtractResponse | None = None
    ocr_backend = "glmocr"
    fallback_warnings: list[str] = []
    # A canned fixture is a GLM-OCR result; it never goes through segmentation.
    # Without the layout models or their package the segmented engine cannot
    # run, which startup has logged once (model_files.log_missing_models): the
    # page goes to GLM-OCR at once. It used to try, and log a traceback for
    # every page read.
    if fixture is None and _full_page_engine(payload) == "segmented" and missing_layout():
        fallback_warnings.append("OCR_ENGINE_FALLBACK:segmented_not_installed")
    elif fixture is None and _full_page_engine(payload) == "segmented":
        try:
            progress = _LineProgressEvents(run_id) if run_id is not None else None
            response, ocr_backend = await asyncio.to_thread(_run_segmented_full_page, payload, image_bytes, progress)
        except _SegmentedPageUnread as exc:
            fallback_warnings.append(f"OCR_ENGINE_FALLBACK:{exc}")
        except Exception as exc:
            public_failure("The segmented engine", exc, logger=_LOGGER)
            fallback_warnings.append(f"OCR_ENGINE_FALLBACK:segmented_failed:{type(exc).__name__}")
    if response is None:
        if fixture is None and glm_switched_off() and get_test_ocr_override(image_bytes) is None:
            raise _no_second_reader(fallback_warnings)
        response = await _run_glm_full_page(payload, image_bytes)
        ocr_backend = "glmocr"
        if fallback_warnings:
            response = response.model_copy(update={"warnings": [*response.warnings, *fallback_warnings]})

    try:
        if run_id is not None:
            await asyncio.to_thread(log_event, run_id, "OCR_DONE", "END", f"Full-page OCR done ({response.ocr_engine or ocr_backend}).")
        pipeline_fields = await asyncio.to_thread(
            _run_full_page_post_ocr_pipeline,
            payload,
            response,
            image_bytes,
            ocr_backend=ocr_backend,
            **({"run_id": run_id} if run_id is not None else {}),
        )
    except Exception as exc:
        # The run, if one was created, is already marked FAILED (audit OCR-005).
        _LOGGER.exception("Full-page post-OCR pipeline failed")
        pipeline_fields = {
            "run_id": getattr(exc, "run_id", None) or run_id,
            "warnings": [f"POST_OCR_PIPELINE_FAILED:{type(exc).__name__}"],
        }

    merged_warnings = list(dict.fromkeys([*list(response.warnings), *list(pipeline_fields.pop("warnings", []) or [])]))
    return response.model_copy(update={**pipeline_fields, "warnings": merged_warnings})


# ── Quality label ranking helper ──────────────────────────────────────

_QUALITY_RANK = {"HIGH": 0, "OK": 1, "RISKY": 2, "UNRELIABLE": 3}


def _attempt_ocr_payload(ocr_result: SaiaOCRResponse, base_warnings: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The payload the retry loop keeps for one OCR result, and its sanity metrics."""
    from app.services.ocr_sanity import _quality_label_from_sanity, compute_sanity, format_sanity_summary

    raw_blob = ocr_result.raw_json if isinstance(ocr_result.raw_json, dict) else {}
    ocr_sanity = compute_sanity(str(ocr_result.text or ""))
    quality_label = raw_blob.get("quality_label") or _quality_label_from_sanity(ocr_sanity)
    sanity_metrics = raw_blob.get("sanity_metrics") or ocr_sanity
    sanity_summary = format_sanity_summary(sanity_metrics)
    payload: dict[str, Any] = {
        "lines": list(ocr_result.lines),
        "text": str(ocr_result.text or ""),
        "script_hint": str(ocr_result.script_hint or "unknown"),
        "detected_language": _normalize_detected_language(ocr_result.detected_language),
        "confidence": float(ocr_result.confidence) if ocr_result.confidence is not None else 0.0,
        "warnings": list(dict.fromkeys([*base_warnings, *ocr_result.warnings, sanity_summary])),
        "quality_label": quality_label,
        "sanity_metrics": sanity_metrics,
    }
    return payload, ocr_sanity


def _attempt_rank(gates_passed: bool, label: str, gibberish: float) -> tuple[int, int, float]:
    """How OCR attempts are ranked, best first: passing the gates, then label, then gibberish.

    The loop stops at the first attempt that passes every gate, and used to
    keep it only if its label or gibberish beat the attempts before; one that
    passed with a worse label was dropped for an earlier attempt that had
    failed, and the run went on with the failing text and its blocked stages
    while counting the gates as passed (audit OCR-002).
    """
    return (0 if gates_passed else 1, _quality_rank(label), gibberish)


def _quality_rank(label: str) -> int:
    """Return numeric rank for quality label (lower = better)."""
    return _QUALITY_RANK.get(label, 4)


@router.post("/ocr/page_with_trace")
async def ocr_page_with_trace(payload: SaiaFullPageExtractRequest) -> dict[str, Any]:
    """Run single-page OCR pipeline with trace logging.

    Implements hard quality gate enforcement with effective seam retry:
      - OCR runs in a retry loop (max_attempts configurable, default 3)
      - Attempt 0: normal OCR with standard tiling
      - Attempt 1+: seam-aware retry using strategy selection
        (grid_shift → seam_band_crop → expand_overlap)
      - NO-OP guard: if retry produces identical text_sha256 or tile_boxes,
        the retry is marked as failed/no-op and the next strategy is tried
      - After each attempt, quality gates are evaluated
      - If any blocking gate fails, downstream stages are SKIPPED
      - If all attempts fail gates, run is marked FAILED_QUALITY
    """
    # ── Configurable retry params ─────────────────────────────────
    MAX_OCR_ATTEMPTS = _MAX_OCR_ATTEMPTS  # from ocr_quality_config

    try:
        image_bytes = decode_image_bytes(payload.image_b64 or "")
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid image_b64 payload: not base64, or not an image.") from exc

    fixture = get_test_ocr_fixture(image_bytes)
    if fixture is not None and fixture.wait_seconds > 0:
        await asyncio.sleep(float(fixture.wait_seconds))

    test_override = get_test_ocr_override(image_bytes)
    if test_override is not None:
        response = _full_page_response_from_glm_ollama_result(test_override, payload)
        try:
            pipeline_fields = await asyncio.to_thread(
                _run_full_page_post_ocr_pipeline,
                payload,
                response,
                image_bytes,
                ocr_backend="glmocr",
            )
        except Exception as exc:
            # Reported as FAILED: the fallback below said COMPLETED (audit OCR-005).
            _LOGGER.exception("Full-page post-OCR pipeline failed")
            pipeline_fields = {
                "run_id": getattr(exc, "run_id", None),
                "status": "FAILED",
                "warnings": [f"POST_OCR_PIPELINE_FAILED:{type(exc).__name__}"],
            }

        merged_warnings = list(
            dict.fromkeys([*list(response.warnings), *list(pipeline_fields.get("warnings", []) or [])])
        )
        final_text = str(pipeline_fields.get("proofread_text") or response.text or "")
        confidence = float(response.confidence or 0.0)
        quality_label = pipeline_fields.get("quality_label")
        downstream_mode = pipeline_fields.get("downstream_mode")
        return {
            "run_id": pipeline_fields.get("run_id"),
            "status": pipeline_fields.get("status", "COMPLETED"),
            "ocr_result": {
                "lines": list(response.lines),
                "text": response.text,
                "script_hint": response.script_hint,
                "detected_language": response.detected_language,
                "confidence": confidence,
                "warnings": merged_warnings,
                "quality_label": quality_label,
                "sanity_metrics": {},
                "quality_label_v2": quality_label,
                "downstream_mode": downstream_mode,
            },
            "proofread_text": final_text,
            "detected_language": response.detected_language,
            "final_confidence": response.confidence,
            "quality_label": quality_label,
            "quality_label_v2": quality_label,
            "effective_quality": None,
            "downstream_mode": downstream_mode,
            "sanity_metrics": {},
            "quality_gates": None,
            "ocr_attempts": [],
            "mention_recall": None,
            "chunks_count": pipeline_fields.get("chunks_count"),
            "mentions_count": pipeline_fields.get("mentions_count"),
            "top_mentions": [],
            "mention_report": pipeline_fields.get("mention_report"),
            "linking_result": None,
            "consolidated_report": pipeline_fields.get("consolidated_report"),
            "authority_report": pipeline_fields.get("authority_report"),
            "ocr_backend_results": [],
        }

    # Get image dimensions for strategy computation. Unreadable bytes (a PDF,
    # say) are bad input: 422, as the decode above and extract_full_page give,
    # not an unhandled 500 (audit OCR-006).
    from PIL import Image as _PILImage
    try:
        with _PILImage.open(io.BytesIO(image_bytes)) as _pil_img:
            img_w, img_h = _pil_img.size
    except Exception as exc:
        # PIL's text only named an in-memory buffer ("cannot identify image file
        # <_io.BytesIO object at 0x...>"); this says what to do instead.
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not an image the server can read. Use PNG, JPEG or TIFF.",
        ) from exc

    asset_ref = (
        str(payload.page_id or "").strip()
        or str(payload.image_id or "").strip()
        or str(payload.document_id or "").strip()
        or "inline:image_b64"
    )
    asset_sha256 = hashlib.sha256(image_bytes).hexdigest()
    run_id = create_run(asset_ref=asset_ref, asset_sha256=asset_sha256)
    log_event(run_id, "RECEIVED", "START", "OCR trace run received.")
    if str(payload.benchmark_text or "").strip():
        insert_ocr_benchmark_reference(
            run_id,
            page_id=payload.page_id,
            source_label=str(payload.benchmark_source or "reference").strip() or "reference",
            reference_text=str(payload.benchmark_text),
        )
        log_event(run_id, "RECEIVED", "INFO", "Stored benchmark/reference text for later OCR comparison.")

    location_suggestions = list(payload.location_suggestions)
    base_warnings: list[str] = []
    if not location_suggestions:
        try:
            location_suggestions = await asyncio.to_thread(_run_segmentation_for_suggestions, image_bytes)
            log_event(run_id, "RECEIVED", "INFO",
                      f"Segmentation location suggestions prepared: {len(location_suggestions)}")
        except Exception as exc:
            base_warnings.append(f"SEGMENTATION_FAILED:{type(exc).__name__}")
            log_event(run_id, "RECEIVED", "ERROR", public_failure("Segmentation", exc, logger=_LOGGER))
    else:
        log_event(run_id, "RECEIVED", "INFO",
                  f"Using provided location suggestions: {len(location_suggestions)}")

    structured_regions = list(payload.regions) or _regions_from_location_suggestions(location_suggestions)
    if not structured_regions and not payload.location_suggestions:
        try:
            structured_regions = await asyncio.to_thread(_run_segmentation_for_regions, image_bytes)
            if structured_regions:
                log_event(run_id, "RECEIVED", "INFO", f"Segmented OCR regions prepared: {len(structured_regions)}")
        except Exception as exc:
            base_warnings.append(f"SEGMENTATION_REGIONS_FAILED:{type(exc).__name__}")
            log_event(run_id, "RECEIVED", "WARN", public_failure("Structured region preparation", exc, logger=_LOGGER))

    if structured_regions:
        try:
            return await _run_segmented_trace_pipeline(
                run_id=run_id,
                asset_ref=asset_ref,
                payload=payload,
                extract_payload=_build_segmented_extract_request(payload, structured_regions),
            )
        except Exception as exc:
            err = public_failure("The traced OCR run", exc, logger=_LOGGER)
            update_run_fields(run_id, status="FAILED", current_stage="FAILED", error=err)
            log_event(run_id, "FAILED", "ERROR", err)
            raise _trace_failure(run_id, exc) from exc

    try:
        # ══════════════════════════════════════════════════════════════
        # OCR RETRY LOOP — attempt 0..MAX_OCR_ATTEMPTS-1
        # Each attempt: run OCR → compute quality → evaluate gates
        # NO-OP guard: if text_sha256 or tile_boxes identical, switch strategy
        # If gates pass → proceed to downstream. If fail → retry or stop.
        # ══════════════════════════════════════════════════════════════
        from app.services.ocr_sanity import (
            compute_sanity, _quality_label_from_sanity,
            quality_gate_enforce, sanity_adjust_confidence,
            force_uncertainty_markers, format_sanity_summary,
        )

        best_ocr_result: SaiaOCRResponse | None = None
        best_ocr_payload: dict[str, Any] | None = None
        best_quality_report: OCRQualityReport | None = None
        best_gate_decisions: dict[str, Any] | None = None
        best_effective_quality: EffectiveQuality | None = None
        best_attempt_idx: int = -1
        gates_ever_passed: bool = False
        best_attempt_key: tuple[int, int, float] | None = None
        best_tiling_plan: TilingPlan | None = None

        # Track previous attempt for NO-OP detection
        prev_text_sha256: str = ""
        prev_tiling_plan: TilingPlan | None = None

        # Build initial tiling plan from location_suggestions
        suggestion_dicts = [
            {"region_id": getattr(s, "region_id", None),
             "category": getattr(s, "category", None),
             "bbox_xywh": list(getattr(s, "bbox_xywh", []))}
            for s in location_suggestions
        ]
        current_plan = default_plan_from_suggestions(suggestion_dicts, img_w, img_h)

        for attempt_idx in range(MAX_OCR_ATTEMPTS):
            # ── Determine tiling strategy for this attempt ────────────
            if attempt_idx == 0:
                effective_suggestions = location_suggestions
            else:
                # Select a retry strategy that changes tile_boxes
                assert prev_tiling_plan is not None
                current_plan = select_retry_strategy(
                    prev_tiling_plan, img_w, img_h,
                    attempt_idx=attempt_idx,
                )
                # Convert TilingPlan → SaiaOCRLocationSuggestion objects
                retry_dicts = plan_to_suggestions(current_plan, img_w, img_h)
                effective_suggestions = [
                    SaiaOCRLocationSuggestion(**d) for d in retry_dicts
                ]
                log_event(run_id, "OCR_RUNNING", "INFO",
                          f"Retry strategy={current_plan.strategy} "
                          f"grid={current_plan.grid} "
                          f"tiles={len(current_plan.tile_boxes)} "
                          f"overlap={current_plan.overlap_pct:.0%}")

            log_event(run_id, "OCR_RUNNING", "START",
                      f"OCR attempt {attempt_idx}/{MAX_OCR_ATTEMPTS-1} "
                      f"strategy={current_plan.strategy}")
            update_run_fields(run_id, status="RUNNING",
                              current_stage="OCR_RUNNING")

            # ── Run OCR ───────────────────────────────────────────────
            ocr_result = await asyncio.to_thread(
                _get_saia_ocr_agent().extract,
                SaiaOCRRequest(
                    image_id=payload.image_id,
                    page_id=payload.page_id,
                    image_b64=payload.image_b64,
                    script_hint_seed=payload.script_hint_seed,
                    apply_proofread=False,
                    location_suggestions=effective_suggestions,
                ),
            )
            log_event(run_id, "OCR_DONE", "END",
                      f"OCR attempt {attempt_idx} complete, "
                      f"model={ocr_result.model_used}")

            # ── Log tile info ─────────────────────────────────────────
            raw_blob = ocr_result.raw_json if isinstance(ocr_result.raw_json, dict) else {}
            if "tile_count" in raw_blob:
                log_event(run_id, "OCR_DONE", "INFO",
                          f"Tile-based OCR: {raw_blob['tile_count']} tiles "
                          f"(strategy={current_plan.strategy}, grid={current_plan.grid}).")
            if raw_blob.get("column_split"):
                log_event(run_id, "OCR_DONE", "INFO",
                          f"Column-split OCR: {raw_blob.get('columns', 2)} cols.")

            # ── Legacy sanity metrics ─────────────────────────────────
            ocr_payload, ocr_sanity = _attempt_ocr_payload(ocr_result, base_warnings)
            quality_label = ocr_payload["quality_label"]
            sanity_metrics = ocr_payload["sanity_metrics"]

            log_event(run_id, "OCR_SANITY", "INFO",
                      f"attempt={attempt_idx} quality_label={quality_label} "
                      f"single_char={ocr_sanity.get('single_char_ratio',0):.3f} "
                      f"weird={ocr_sanity.get('weird_ratio',0):.3f} "
                      f"leading_frag={ocr_sanity.get('leading_fragment_ratio',0):.3f}")

            # ── Compute text hash for NO-OP detection ─────────────────
            text_sha256 = hashlib.sha256(
                (ocr_payload["text"] or "").encode()
            ).hexdigest()
            current_plan.text_sha256 = text_sha256

            # ── NO-OP guard + auto-escalation ─────────────────────────
            noop_detected = False
            if attempt_idx > 0 and prev_tiling_plan is not None:
                noop_detected = is_noop_retry(
                    prev_text_sha256, text_sha256,
                    prev_tiling_plan, current_plan,
                )
                if noop_detected:
                    log_event(run_id, "OCR_DONE", "WARN",
                              f"NO-OP detected on attempt {attempt_idx}: "
                              f"text_sha256 {'identical' if text_sha256 == prev_text_sha256 else 'different'}, "
                              f"tile_boxes {'identical' if current_plan.boxes_signature() == prev_tiling_plan.boxes_signature() else 'different'}. "
                              f"Auto-escalating to next strategy.")
                    # Auto-escalate: immediately pick a different strategy
                    escalated_plan = select_retry_strategy(
                        current_plan, img_w, img_h,
                        attempt_idx=attempt_idx + 10,  # high idx to force fallback chain
                    )
                    if escalated_plan.boxes_signature() != current_plan.boxes_signature():
                        log_event(run_id, "OCR_DONE", "INFO",
                                  f"NOOP escalation: re-running OCR with "
                                  f"strategy={escalated_plan.strategy} "
                                  f"grid={escalated_plan.grid}")
                        current_plan = escalated_plan
                        retry_dicts = plan_to_suggestions(current_plan, img_w, img_h)
                        effective_suggestions = [
                            SaiaOCRLocationSuggestion(**d) for d in retry_dicts
                        ]
                        ocr_result = await asyncio.to_thread(
                            _get_saia_ocr_agent().extract,
                            SaiaOCRRequest(
                                image_id=payload.image_id,
                                page_id=payload.page_id,
                                image_b64=payload.image_b64,
                                script_hint_seed=payload.script_hint_seed,
                                apply_proofread=False,
                                location_suggestions=effective_suggestions,
                            ),
                        )
                        # Rebuild the whole payload from the new result. Only lines
                        # and text were replaced, so the new text went on with the
                        # discarded result's confidence, language and quality
                        # (audit OCR-003).
                        ocr_payload, _ = _attempt_ocr_payload(ocr_result, base_warnings)
                        quality_label = ocr_payload["quality_label"]
                        sanity_metrics = ocr_payload["sanity_metrics"]
                        text_sha256 = hashlib.sha256(
                            (ocr_payload["text"] or "").encode()
                        ).hexdigest()
                        current_plan.text_sha256 = text_sha256
                        noop_detected = False  # no longer a NOOP
                        log_event(run_id, "OCR_DONE", "INFO",
                                  f"NOOP escalation OCR complete, new text_hash={text_sha256[:12]}")
                    else:
                        log_event(run_id, "OCR_DONE", "WARN",
                                  f"NOOP escalation failed to change geometry. "
                                  f"Recording as NOOP attempt.")

            # ── Quality report (language-aware when a profile exists) ──
            prev_tokens = None
            if best_ocr_payload is not None:
                prev_tokens = [t for t in (best_ocr_payload["text"] or "").split() if t]
            ocr_quality_report = compute_quality_report(
                ocr_payload["text"],
                run_id=run_id,
                pass_idx=attempt_idx,
                previous_pass_tokens=prev_tokens,
                language=_quality_language(ocr_payload.get("detected_language")),
            )
            hardened_quality_label = ocr_quality_report.quality_label
            insert_ocr_quality_report(run_id, ocr_quality_report.to_dict())

            log_event(run_id, "QUALITY_REPORT", "INFO",
                      f"attempt={attempt_idx} quality_label_v2={hardened_quality_label} "
                      f"gibberish={ocr_quality_report.gibberish_score:.4f} "
                      f"lead_frag={ocr_quality_report.leading_fragment_ratio:.4f} "
                      f"seam_frag={ocr_quality_report.seam_fragment_ratio:.4f} "
                      f"nwl={ocr_quality_report.non_wordlike_frac:.4f} "
                      f"entropy={ocr_quality_report.char_entropy:.4f}")

            # ── Enforce quality gates ─────────────────────────────────
            _lex_lang = ocr_payload.get("detected_language", "unknown")
            _lex_score = _lexical_plausibility(ocr_payload["text"], _lex_lang) if _lex_lang != "unknown" else None
            gate_decisions = enforce_quality_gates(
                ocr_quality_report, run_id=run_id,
                lexical_plausibility=_lex_score,
            )
            downstream_mode = gate_decisions["downstream_mode"]
            log_event(run_id, "QUALITY_GATES", "INFO", format_gate_report(gate_decisions))

            has_blocking_failure = bool(gate_decisions.get("blocked_stages"))
            all_gates_passed = all(
                g["passed"] for g in gate_decisions.get("gates", {}).values()
            )

            # ── Build unified EffectiveQuality ────────────────────────
            effective_quality = build_effective_quality(
                ocr_quality_report, gate_decisions,
                confidence=ocr_payload["confidence"],
            )

            # ── Record attempt in DB ──────────────────────────────────
            eff_frag = frag_gate_value(
                ocr_quality_report.leading_fragment_ratio,
                ocr_quality_report.seam_fragment_ratio,
            )
            retry_reason = "initial" if attempt_idx == 0 else (
                "seam_retry" if gate_decisions.get("seam_retry_required") else "quality_retry"
            )
            insert_ocr_attempt(run_id, {
                "attempt_idx": attempt_idx,
                "tiling_strategy": current_plan.strategy,
                "tile_grid": current_plan.grid,
                "overlap_pct": current_plan.overlap_pct,
                "tile_count": len(current_plan.tile_boxes) or raw_blob.get("tile_count"),
                "tile_boxes_json": current_plan.tile_boxes,
                "preproc_json": current_plan.preproc,
                "model_used": ocr_result.model_used,
                "text_sha256": text_sha256,
                "text_hash": text_sha256[:16],
                "quality_label": hardened_quality_label,
                "effective_quality_json": effective_quality.to_dict(),
                "gibberish_score": ocr_quality_report.gibberish_score,
                "leading_fragment_ratio": ocr_quality_report.leading_fragment_ratio,
                "seam_fragment_ratio": ocr_quality_report.seam_fragment_ratio,
                "non_wordlike_frac": ocr_quality_report.non_wordlike_frac,
                "char_entropy": ocr_quality_report.char_entropy,
                "uncertainty_density": ocr_quality_report.uncertainty_density,
                "cross_pass_stability": ocr_quality_report.cross_pass_stability,
                "gates_passed": all_gates_passed,
                "noop_detected": noop_detected,
                "decision": "NOOP" if noop_detected else ("PASS" if all_gates_passed else "FAIL"),
                "ocr_text": ocr_payload["text"][:2000] if ocr_payload["text"] else None,
                "detail_json": {
                    "downstream_mode": downstream_mode,
                    "blocked_stages": gate_decisions.get("blocked_stages", []),
                    "seam_retry_required": gate_decisions.get("seam_retry_required", False),
                    "noop_detected": noop_detected,
                    "reason": retry_reason,
                    "lead_frag": ocr_quality_report.leading_fragment_ratio,
                    "seam_frag": ocr_quality_report.seam_fragment_ratio,
                    "max_frag_used_for_gate": eff_frag,
                    "cross_pass_stability": ocr_quality_report.cross_pass_stability,
                    "thresholds": {
                        "LEADING_FRAG_HARD_LIMIT": LEADING_FRAG_HARD_LIMIT,
                        "SEAM_FRAG_HARD_LIMIT": SEAM_FRAG_HARD_LIMIT,
                        "CROSS_PASS_STABILITY_MIN": CROSS_PASS_STABILITY_MIN,
                    },
                },
            })

            # ── Track best attempt ────────────────────────────────────
            attempt_key = _attempt_rank(all_gates_passed, hardened_quality_label, ocr_quality_report.gibberish_score)
            is_better = best_attempt_key is None or attempt_key < best_attempt_key
            if is_better:
                best_attempt_key = attempt_key
                best_ocr_result = ocr_result
                best_ocr_payload = ocr_payload
                best_quality_report = ocr_quality_report
                best_gate_decisions = gate_decisions
                best_effective_quality = effective_quality
                best_attempt_idx = attempt_idx
                best_tiling_plan = current_plan

            if all_gates_passed:
                gates_ever_passed = True
                log_event(run_id, "QUALITY_GATES", "INFO",
                          f"All gates PASSED on attempt {attempt_idx}. "
                          f"Proceeding to downstream stages.")
                break  # no need to retry

            # Gates failed — decide whether to retry
            prev_text_sha256 = text_sha256
            prev_tiling_plan = current_plan

            if attempt_idx < MAX_OCR_ATTEMPTS - 1:
                if gate_decisions.get("seam_retry_required"):
                    log_event(run_id, "QUALITY_GATES", "INFO",
                              f"Gates FAILED on attempt {attempt_idx} "
                              f"(seam_retry_required). Scheduling retry with "
                              f"strategy selection (grid_shift/seam_band_crop/expand).")
                    update_run_fields(run_id, current_stage="SEAM_RETRY_PENDING")
                elif has_blocking_failure:
                    log_event(run_id, "QUALITY_GATES", "INFO",
                              f"Gates FAILED on attempt {attempt_idx} "
                              f"(blocked_stages={gate_decisions['blocked_stages']}). "
                              f"Scheduling retry.")
                    update_run_fields(run_id, current_stage="QUALITY_RETRY_PENDING")
                else:
                    log_event(run_id, "QUALITY_GATES", "INFO",
                              f"Quality {hardened_quality_label} on attempt "
                              f"{attempt_idx}. Scheduling retry.")
                    update_run_fields(run_id, current_stage="QUALITY_RETRY_PENDING")
            else:
                log_event(run_id, "QUALITY_GATES", "INFO",
                          f"All {MAX_OCR_ATTEMPTS} attempts exhausted. "
                          f"Best attempt={best_attempt_idx}, "
                          f"quality={best_quality_report.quality_label if best_quality_report else 'UNKNOWN'}.")

        # ══════════════════════════════════════════════════════════════
        # POST-RETRY: Use best attempt results for the rest of the pipeline
        # ══════════════════════════════════════════════════════════════
        assert best_ocr_result is not None
        assert best_ocr_payload is not None
        assert best_quality_report is not None
        assert best_gate_decisions is not None
        assert best_effective_quality is not None

        ocr_result = best_ocr_result
        ocr_payload = best_ocr_payload
        # The legacy label of the kept attempt. The loop variable held the last
        # attempt's, and was stored beside the kept attempt's text (audit OCR-007).
        quality_label = ocr_payload["quality_label"]
        ocr_quality_report = best_quality_report
        gate_decisions = best_gate_decisions
        effective_quality = best_effective_quality
        hardened_quality_label = ocr_quality_report.quality_label
        downstream_mode = gate_decisions["downstream_mode"]

        # ── Cross-pass stability: compute if not yet done and borderline ──
        # If attempt 0 is not HIGH, or near fragment thresholds, or
        # seam_retry_required, compute stability via a controlled perturbation.
        if ocr_quality_report.cross_pass_stability < 0:
            needs_stability = (
                hardened_quality_label not in ("HIGH",)
                or ocr_quality_report.seam_retry_required
                or frag_gate_value(
                    ocr_quality_report.leading_fragment_ratio,
                    ocr_quality_report.seam_fragment_ratio,
                ) >= SEAM_FRAG_HARD_LIMIT * 0.7
            )
            # Perturbs the plan of the attempt that was kept. It used to wait for
            # prev_tiling_plan, which is set only when an attempt fails, so a run
            # whose first attempt passed as OK never got a stability pass; and it
            # perturbed the last attempt's plan, not the kept one (audit OCR-008).
            if needs_stability and best_tiling_plan is not None:
                from app.services.seam_strategies import expand_overlap as _expand_for_stability
                stability_plan = _expand_for_stability(
                    best_tiling_plan.tile_boxes, img_w, img_h,
                    expand_pct=0.10, attempt_idx=99,
                )
                stability_dicts = plan_to_suggestions(stability_plan, img_w, img_h)
                stability_suggestions = [
                    SaiaOCRLocationSuggestion(**d) for d in stability_dicts
                ]
                try:
                    stability_result = await asyncio.to_thread(
                        _get_saia_ocr_agent().extract,
                        SaiaOCRRequest(
                            image_id=payload.image_id,
                            page_id=payload.page_id,
                            image_b64=payload.image_b64,
                            script_hint_seed=payload.script_hint_seed,
                            apply_proofread=False,
                            location_suggestions=stability_suggestions,
                        ),
                    )
                    stability_text = str(stability_result.text or "")
                    cross_pass_stab = compute_cross_pass_stability(
                        ocr_payload["text"], stability_text,
                    )
                    ocr_quality_report.cross_pass_stability = cross_pass_stab
                    # Update effective quality and gate decisions with new stability
                    _stab_lex_lang = ocr_payload.get("detected_language", "unknown")
                    _stab_lex_score = _lexical_plausibility(ocr_payload["text"], _stab_lex_lang) if _stab_lex_lang != "unknown" else None
                    gate_decisions = enforce_quality_gates(
                        ocr_quality_report, run_id=run_id,
                        lexical_plausibility=_stab_lex_score,
                    )
                    effective_quality = build_effective_quality(
                        ocr_quality_report, gate_decisions,
                        confidence=ocr_payload["confidence"],
                    )
                    hardened_quality_label = ocr_quality_report.quality_label
                    downstream_mode = gate_decisions["downstream_mode"]
                    log_event(run_id, "CROSS_PASS_STABILITY", "INFO",
                              f"Cross-pass stability computed: {cross_pass_stab:.4f} "
                              f"(threshold={CROSS_PASS_STABILITY_MIN})")

                    # ── Apply uncertainty markers if warranted ────────
                    eff_frag_val = frag_gate_value(
                        ocr_quality_report.leading_fragment_ratio,
                        ocr_quality_report.seam_fragment_ratio,
                    )
                    processed_text, markers_count = apply_uncertainty_markers(
                        ocr_payload["text"],
                        cross_pass_text=stability_text,
                        cross_pass_stability=cross_pass_stab,
                        frag_gate_val=eff_frag_val,
                        uncertainty_dens=ocr_quality_report.uncertainty_density,
                    )
                    if markers_count > 0:
                        ocr_payload["text"] = processed_text
                        ocr_payload["lines"] = processed_text.splitlines()
                        log_event(run_id, "UNCERTAINTY_ENFORCEMENT", "INFO",
                                  f"Inserted {markers_count} uncertainty markers.")
                except Exception as stab_exc:
                    log_event(run_id, "CROSS_PASS_STABILITY", "WARN",
                              public_failure("The stability pass", stab_exc, logger=_LOGGER))

        # Overlay hardened fields
        ocr_payload["quality_label_v2"] = hardened_quality_label
        ocr_payload["downstream_mode"] = downstream_mode
        # Add seam warning if relevant
        if gate_decisions.get("seam_retry_required"):
            ocr_payload["warnings"] = list(dict.fromkeys(
                [*ocr_payload["warnings"], "SEAM_RETRY_REQUIRED"]
            ))

        update_run_fields(
            run_id,
            current_stage="OCR_DONE",
            script_hint=ocr_payload["script_hint"],
            detected_language=ocr_payload["detected_language"],
            confidence=ocr_payload["confidence"],
            warnings_json=json.dumps({
                "warnings": ocr_payload["warnings"],
                "quality_label": quality_label,
                "quality_label_v2": hardened_quality_label,
                "sanity_metrics": ocr_payload.get("sanity_metrics", {}),
            }, ensure_ascii=False),
            ocr_lines_json=json.dumps(ocr_payload["lines"], ensure_ascii=False),
            ocr_text=ocr_payload["text"],
        )

        # ══════════════════════════════════════════════════════════════
        # HARD GATE CHECK — stop if any blocking gate failed
        # If gates never passed after all attempts, mark FAILED_QUALITY
        # and return WITHOUT running downstream stages.
        # ══════════════════════════════════════════════════════════════
        has_blocking = bool(gate_decisions.get("blocked_stages"))

        if not gates_ever_passed and has_blocking:
            blocked_stages = gate_decisions.get("blocked_stages", [])
            failure_reason = (
                f"Quality gates FAILED after {MAX_OCR_ATTEMPTS} attempts. "
                f"quality_label_v2={hardened_quality_label}, "
                f"blocked_stages={blocked_stages}, "
                f"gibberish={ocr_quality_report.gibberish_score:.4f}, "
                f"lead_frag={ocr_quality_report.leading_fragment_ratio:.4f}, "
                f"seam_frag={ocr_quality_report.seam_fragment_ratio:.4f}, "
                f"nwl={ocr_quality_report.non_wordlike_frac:.4f}"
            )
            log_event(run_id, "QUALITY_BLOCKED", "ERROR", failure_reason)
            update_run_fields(
                run_id,
                status="FAILED_QUALITY",
                current_stage="QUALITY_BLOCKED",
                error=failure_reason,
                proofread_text=ocr_payload["text"],  # keep best text
            )

            return {
                "run_id": run_id,
                "status": "FAILED_QUALITY",
                "ocr_result": ocr_payload,
                "proofread_text": None,
                "detected_language": ocr_payload["detected_language"],
                "final_confidence": ocr_payload["confidence"],
                "quality_label": ocr_payload.get("quality_label", quality_label),
                "quality_label_v2": hardened_quality_label,
                "effective_quality": effective_quality.to_dict(),
                "downstream_mode": downstream_mode,
                "sanity_metrics": ocr_payload.get("sanity_metrics", {}),
                "quality_gates": gate_decisions,
                "ocr_attempts": list_ocr_attempts(run_id),
                "failure_reason": failure_reason,
                # Downstream stages NOT executed
                "chunks_count": 0,
                "mentions_count": 0,
                "top_mentions": [],
                "mention_report": None,
                "mention_recall": None,
                "linking_result": None,
                "consolidated_report": None,
            }

        # ══════════════════════════════════════════════════════════════
        # DOWNSTREAM: PROOFREAD (only if gates allow)
        # ══════════════════════════════════════════════════════════════
        log_event(run_id, "PROOFREAD_RUNNING", "START", "Calling proofreader agent.")
        update_run_fields(run_id, current_stage="PROOFREAD_RUNNING")

        proofread_text = ocr_payload["text"]
        if payload.apply_proofread and ocr_payload["text"].strip():
            proofreader = OcrProofreaderAgent(
                client=_get_saia_ocr_agent().client,
                model_override=ocr_result.model_used or None,
            )
            proofread_text = await asyncio.to_thread(
                proofreader.proofread,
                ocr_payload["text"],
                ocr_payload["script_hint"],
                ocr_payload["detected_language"],
            )
            if not str(proofread_text or "").strip():
                proofread_text = ocr_payload["text"]
                log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                          "Proofreader returned empty; using OCR text.")
        else:
            log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                      "Proofreader skipped by request or empty OCR.")

        # ── Proofreading quality guard ────────────────────────────────
        if payload.apply_proofread and str(proofread_text or "").strip() and proofread_text != ocr_payload["text"]:
            guarded_text, proof_accepted, proof_reason = proofreading_quality_guard(
                ocr_payload["text"], proofread_text, ocr_quality_report,
            )
            if not proof_accepted:
                proofread_text = guarded_text
                ocr_payload["warnings"] = list(dict.fromkeys(
                    [*ocr_payload["warnings"], f"PROOFREAD_REJECTED:{proof_reason}"]
                ))
                log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                          f"Proofreading rejected: {proof_reason}")
            else:
                log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                          f"Proofreading accepted: {proof_reason}")

        # ── Post-proofread quality gate (legacy sanity) ───────────────
        final_text_for_gate = str(proofread_text or "").strip()
        if final_text_for_gate:
            post_sanity = compute_sanity(final_text_for_gate)
            if post_sanity["single_char_ratio"] > 0.10 or post_sanity["weird_ratio"] > 0.15:
                gated_lines, mask_count = quality_gate_enforce(
                    [ln for ln in final_text_for_gate.splitlines() if ln.strip()]
                )
                if mask_count > 0:
                    proofread_text = "\n".join(gated_lines).strip()
                    ocr_payload["warnings"] = list(dict.fromkeys(
                        [*ocr_payload["warnings"], f"QUALITY_GATE_MASKED:{mask_count}_lines"]
                    ))
                    log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                              f"Quality gate masked {mask_count} suspicious lines.")
                    post_sanity = compute_sanity(proofread_text)

            forced_lines, forced_count = force_uncertainty_markers(
                [ln for ln in (proofread_text or "").splitlines() if ln.strip()],
                post_sanity,
            )
            if forced_count > 0:
                proofread_text = "\n".join(forced_lines).strip()
                ocr_payload["warnings"] = list(dict.fromkeys(
                    [*ocr_payload["warnings"], f"FORCED_UNCERTAINTY:{forced_count}"]
                ))
                log_event(run_id, "PROOFREAD_RUNNING", "INFO",
                          f"Forced {forced_count} uncertainty markers.")
                post_sanity = compute_sanity(proofread_text)
            quality_label = _quality_label_from_sanity(post_sanity)
            sanity_metrics = post_sanity
            ocr_payload["confidence"] = sanity_adjust_confidence(
                ocr_payload["confidence"], post_sanity
            )
            ocr_payload["quality_label"] = quality_label
            ocr_payload["sanity_metrics"] = sanity_metrics
            sanity_summary = format_sanity_summary(post_sanity)
            ocr_payload["warnings"] = [
                w for w in ocr_payload["warnings"]
                if not str(w).startswith("SANITY ")
            ]
            ocr_payload["warnings"] = list(dict.fromkeys(
                [*ocr_payload["warnings"], sanity_summary]
            ))

        log_event(run_id, "PROOFREAD_DONE", "END", "Proofreading complete.")

        # ── Post-proofread quality report update ──────────────────────
        final_pipeline_text = str(proofread_text or "").strip() or str(ocr_payload["text"] or "")
        if final_pipeline_text and final_pipeline_text != ocr_payload["text"]:
            post_proof_report = compute_quality_report(
                final_pipeline_text,
                run_id=run_id,
                pass_idx=best_attempt_idx + 10,  # offset to distinguish from OCR passes
                previous_pass_tokens=[
                    t for t in (ocr_payload["text"] or "").split() if t
                ],
                language=_quality_language(ocr_payload.get("detected_language")),
            )
            hardened_quality_label = post_proof_report.quality_label
            insert_ocr_quality_report(run_id, post_proof_report.to_dict())
            _pp_lex_lang = ocr_payload.get("detected_language", "unknown")
            _pp_lex_score = _lexical_plausibility(final_pipeline_text, _pp_lex_lang) if _pp_lex_lang != "unknown" else None
            gate_decisions = enforce_quality_gates(
                post_proof_report, run_id=run_id,
                lexical_plausibility=_pp_lex_score,
            )
            downstream_mode = gate_decisions["downstream_mode"]
            ocr_payload["quality_label_v2"] = hardened_quality_label
            ocr_payload["downstream_mode"] = downstream_mode
            ocr_quality_report = post_proof_report
            log_event(run_id, "QUALITY_REPORT", "INFO",
                      f"post_proofread quality_label_v2={hardened_quality_label}")

        update_run_fields(
            run_id,
            current_stage="PROOFREAD_DONE",
            proofread_text=proofread_text,
            confidence=ocr_payload["confidence"],
            warnings_json=json.dumps({
                "warnings": ocr_payload["warnings"],
                "quality_label": ocr_payload.get("quality_label", quality_label),
                "quality_label_v2": hardened_quality_label,
            }, ensure_ascii=False),
        )

        # ══════════════════════════════════════════════════════════════
        # DOWNSTREAM: analysis, authority linking, search decision, index
        # (trace_pipeline.run_downstream_stages, shared with the other two
        # pipelines; audit OCR-011). In a worker thread: all of it blocks.
        # ══════════════════════════════════════════════════════════════
        base_text_source = "proofread" if str(proofread_text or "").strip() else "ocr"
        downstream = await asyncio.to_thread(
            run_downstream_stages,
            run_id,
            asset_ref,
            base_text=(
                str(proofread_text or "").strip() if base_text_source == "proofread" else str(ocr_payload["text"] or "")
            ),
            base_text_source=base_text_source,
            recall_text=str(proofread_text or "").strip() or str(ocr_payload["text"] or ""),
            stored_proofread_text=proofread_text,
            quality_label=hardened_quality_label,
            gate_decisions=gate_decisions,
            script_family=ocr_quality_report.script_family,
            high_recall=True,
            ocr_payload=ocr_payload,
        )

        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "ocr_result": ocr_payload,
            "proofread_text": proofread_text,
            "detected_language": ocr_payload["detected_language"],
            "final_confidence": ocr_payload["confidence"],
            "quality_label": ocr_payload.get("quality_label", quality_label),
            "quality_label_v2": hardened_quality_label,
            "effective_quality": effective_quality.to_dict(),
            "downstream_mode": downstream_mode,
            "sanity_metrics": ocr_payload.get("sanity_metrics", {}),
            "quality_gates": gate_decisions,
            "ocr_attempts": list_ocr_attempts(run_id),
            "mention_recall": downstream["mention_recall"],
            "chunks_count": downstream["chunks_count"],
            "mentions_count": downstream["mentions_count"],
            "top_mentions": downstream["top_mentions"],
            "mention_report": downstream["mention_report"],
            "linking_result": downstream["linking_result"],
            "consolidated_report": downstream["consolidated_report"],
            "authority_report": downstream["authority_report"],
        }
    except Exception as exc:
        err = public_failure("The traced OCR run", exc, logger=_LOGGER)
        update_run_fields(run_id, status="FAILED", current_stage="FAILED", error=err)
        log_event(run_id, "FAILED", "ERROR", err)
        raise _trace_failure(run_id, exc) from exc


@router.get("/ocr/trace/{run_id}")
def ocr_trace_snapshot(run_id: str) -> dict[str, Any]:
    snapshot = _build_trace_snapshot(run_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return snapshot


# Statuses a run does not leave. FAILED_QUALITY was missing, so a run stopped
# by the quality gates kept its stream open for good (audit OCR-010).
_TERMINAL_RUN_STATUSES = frozenset({"COMPLETED", "FAILED", "FAILED_QUALITY"})
# A run that never reaches one (the process restarted mid-run) must not hold
# the stream open forever either.
_TRACE_STREAM_MAX_SECONDS = 60 * 60


# Each open stream rebuilds a snapshot (several SQLite queries, about 2.4 ms)
# on every poll, and streams were uncapped: about 160 kept a core busy
# (security review S1). They are capped, and the poll slows from 0.4 s to at
# most 1 s while nothing changes, so a reading's per-line progress (logged at
# least once a second) still arrives within about a second.
_TRACE_STREAM_FAST_POLL_SECONDS = 0.4
_TRACE_STREAM_SLOW_POLL_SECONDS = 1.0
_open_trace_streams = 0
# One client with one reserved run opened all 32 streams and another user's
# stream was refused (second security review, E). The workspace opens one
# stream per read and falls back to polling when refused; three per run leave
# room for a reload or a second tab.
_TRACE_STREAM_MAX_PER_RUN = 3
_open_trace_streams_by_run: dict[str, int] = {}


@router.get("/ocr/trace/stream/{run_id}")
async def ocr_trace_stream(run_id: str) -> StreamingResponse:
    global _open_trace_streams
    if await asyncio.to_thread(get_run, run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    cap = max(1, int(_app_settings.ocr_trace_stream_max_open))
    # Counted and taken with no await in between: the event loop runs one
    # request at a time here, so the check cannot be passed twice.
    if _open_trace_streams >= cap:
        raise HTTPException(
            status_code=429,
            detail=f"Too many trace streams are open ({_open_trace_streams}). Close one, or poll /ocr/trace/{{run_id}}.",
        )
    if _open_trace_streams_by_run.get(run_id, 0) >= _TRACE_STREAM_MAX_PER_RUN:
        raise HTTPException(
            status_code=429,
            detail=(
                f"{_TRACE_STREAM_MAX_PER_RUN} trace streams are already open for this run. "
                "Close one, or poll /ocr/trace/{run_id}."
            ),
        )
    _open_trace_streams += 1
    _open_trace_streams_by_run[run_id] = _open_trace_streams_by_run.get(run_id, 0) + 1

    async def event_stream():
        global _open_trace_streams
        try:
            async for chunk in _trace_events(run_id):
                yield chunk
        finally:
            _open_trace_streams -= 1
            left = _open_trace_streams_by_run.get(run_id, 1) - 1
            if left > 0:
                _open_trace_streams_by_run[run_id] = left
            else:
                _open_trace_streams_by_run.pop(run_id, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        # X-Accel-Buffering: a buffering reverse proxy (nginx) otherwise holds
        # the events back and delivers them together when the stream ends.
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


async def _trace_events(run_id: str):
    last_signature: tuple[Any, ...] | None = None
    interval = _TRACE_STREAM_FAST_POLL_SECONDS
    deadline = time.monotonic() + _TRACE_STREAM_MAX_SECONDS
    while time.monotonic() < deadline:
        # Off the event loop: it is several SQLite queries, every 0.4 s per
        # watching client (audit DB-03).
        snapshot = await asyncio.to_thread(_build_trace_snapshot, run_id)
        if snapshot is None:
            payload = {"run_id": run_id, "status": "FAILED", "error": "Run disappeared from database."}
            yield f"event: snapshot\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            break

        run = snapshot.get("run") or {}
        events = snapshot.get("events") or []
        signature = (
            run.get("updated_at"),
            run.get("current_stage"),
            run.get("status"),
            len(events),
        )
        if signature != last_signature:
            yield f"event: snapshot\ndata: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            last_signature = signature
            interval = _TRACE_STREAM_FAST_POLL_SECONDS
        else:
            interval = min(_TRACE_STREAM_SLOW_POLL_SECONDS, interval * 1.5)

        status = str(run.get("status") or "").upper()
        if status in _TERMINAL_RUN_STATUSES:
            break
        # A reservation nobody claimed in time will never run: end its stream.
        if status == RESERVED_RUN_STATUS and str(run.get("created_at") or "") < _reservation_cutoff():
            break
        await asyncio.sleep(interval)

    yield "event: end\ndata: done\n\n"


@router.get("/ocr/trace/{run_id}/tables")
def ocr_trace_tables(run_id: str, limit: int = Query(default=1000, ge=1, le=10000)) -> dict[str, Any]:
    """The run's tables, each its first *limit* rows in its usual order (default 1,000, at most 10,000).

    Every table was returned whole (security review S3).
    """
    if get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return {
        "run_id": run_id,
        "tables": [
            table_view_for_run(run_id, limit),
            table_view_for_events(run_id, limit),
            table_view_for_ocr_backend_results(run_id, limit),
            table_view_for_chunks(run_id, limit),
            table_view_for_entity_mentions(run_id, limit),
            table_view_for_entity_candidates(run_id, limit),
            table_view_for_entity_decisions(run_id, limit),
            table_view_for_entity_attempts(run_id, limit),
        ],
    }
