"""/v2 routes. Thin: validation + delegation to service/registry; no business logic."""
from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Literal

import annotated_types
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from backend.api.v2 import config, history, lab_parser, service, wearable
from backend.api.v2.errors import HistoryUnavailableError, RegistryUnavailableError
from backend.api.v2.preprocessing import FEATURE_SPECS, REQUIRED_FIELDS, input_field_names
from backend.api.v2.registry import DISEASES, MODES, ModelRegistry, text_fingerprint
from backend.database import database
from backend.api.v2.schemas import (
    HistoryDeleteResponse,
    HistoryDetail,
    HistoryList,
    LabReportParse,
    ModeAInputs,
    ModeBInputs,
    PredictRequest,
    PredictResponse,
    WearableRecordsRequest,
    WearableSummary,
)

log = logging.getLogger("backend.api.v2")
router = APIRouter(prefix="/v2", tags=["v2"])


MIN_CLIENT_ID_LENGTH = 8
MAX_CLIENT_ID_LENGTH = 128
_CLIENT_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def get_optional_client_id(x_client_id: str | None = Header(default=None, alias="X-Client-ID")) -> str | None:
    """Per-browser history scope (trimmed). None when the header is missing or blank.

    Format: 8-128 characters of [A-Za-z0-9_-] (the frontend sends a UUID). There is deliberately
    no shared fallback id: header-less callers can still predict but cannot store or read history,
    so one caller can never see another's submissions through a common bucket.
    """
    value = (x_client_id or "").strip()
    if not value:
        return None
    if not (MIN_CLIENT_ID_LENGTH <= len(value) <= MAX_CLIENT_ID_LENGTH) or not _CLIENT_ID_RE.fullmatch(value):
        raise HTTPException(
            status_code=422,
            detail=f"X-Client-ID must be {MIN_CLIENT_ID_LENGTH}-{MAX_CLIENT_ID_LENGTH} characters of letters, digits, '-' or '_'.",
        )
    return value


def get_client_id(client_id: str | None = Depends(get_optional_client_id)) -> str:
    """History endpoints require a client id."""
    if client_id is None:
        raise HTTPException(status_code=400, detail="An X-Client-ID header is required to access saved history.")
    return client_id


def get_registry(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "v2_registry", None)
    if registry is None:
        # Startup reasons (paths, exception text) are logged server-side only, never returned.
        raise RegistryUnavailableError("The assessment models are unavailable.")
    return registry


@router.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    registry: ModelRegistry = Depends(get_registry),
    client_id: str | None = Depends(get_optional_client_id),
):
    try:
        return service.predict(registry, body, client_id)
    except Exception:
        request_id = str(uuid.uuid4())
        log.exception("v2_predict_failed request_id=%s", request_id)
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": request_id})


@router.get("/health")
def health(request: Request):
    registry = getattr(request.app.state, "v2_registry", None)
    if registry is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "database_backend": database.backend_name(),
                # count only: the reasons can contain filesystem paths and exception text (see server log)
                "startup_error_count": len(getattr(request.app.state, "v2_startup_errors", []) or []),
            },
        )
    configs = {
        b.config_key: {
            "loaded": True,
            "n_features": len(b.features),
            "threshold": b.threshold,
            "model_name": b.model_name,
            "artifact_sha256": b.sha256,
            "explanations_available": b.explainer is not None,
        }
        for b in registry.all()
    }
    degraded = any(not c["explanations_available"] for c in configs.values())
    return {
        "status": "degraded" if degraded else "ok",
        "database_backend": database.backend_name(),
        "results_sha256": registry.results_sha256,
        "sklearn_expected": registry.sklearn_expected,
        "versions_runtime": registry.versions_runtime,
        "sklearn_version_matches": registry.versions_runtime["scikit-learn"] == registry.sklearn_expected,
        "configs": configs,
    }


@router.get("/model-metrics")
def model_metrics(registry: ModelRegistry = Depends(get_registry)):
    """Offline research evaluation only (from stage_1f_results.json). No per-user data."""
    out = {}
    for b in registry.all():
        r = b.record
        out[b.config_key] = {
            "disease": b.disease,
            "mode": b.mode,
            "model_name": b.model_name,
            "locked_threshold": b.threshold,
            "calibration": r["selected_calibration_method"],
            "n_train": r["n_train"],
            "n_val": r["n_val"],
            "n_test": r["n_test"],
            "test_metrics": r["test_metrics"],
            "test_binary_at_locked_threshold": r["test_binary_at_optimized_threshold"],
        }
    return {"evaluation": "offline_held_out_nhanes_test_split", "caveats": list(config.METRICS_CAVEATS), "configs": out}


_visuals_cache: dict[str, dict] = {}


def _load_visuals(registry: ModelRegistry) -> dict | None:
    """Precomputed chart data (backend/ml/scripts/build_performance_visuals.py), cached per results
    file. None when the asset is missing or was built from a different stage_1f_results.json (compared
    by a line-ending independent fingerprint, so Windows-built assets match a Linux deployment)."""
    fingerprint = text_fingerprint(registry.results_path)
    if fingerprint not in _visuals_cache:
        path = config.ASSETS_DIR / "performance_visuals.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("model visuals asset missing or unreadable: %s", path.name)
            return None
        if payload.get("source_results_fingerprint") != fingerprint:
            log.warning("model visuals asset is stale (built from a different results file)")
            return None
        for c in payload.get("configs", {}).values():
            for row in c.get("shap_global", []):
                spec = FEATURE_SPECS.get(row["feature"])
                row["label"] = spec.label if spec else row["feature"].replace("_", " ")
        _visuals_cache[fingerprint] = payload
    return _visuals_cache[fingerprint]


@router.get("/model-visuals")
def model_visuals(registry: ModelRegistry = Depends(get_registry)):
    """Chart data for the Model performance page: ROC points, risk-score histograms, decile calibration,
    confusion counts at the locked threshold and the global SHAP ranking. Offline test-split aggregates
    only (no per-user data), verified against the loaded results file."""
    payload = _load_visuals(registry)
    if payload is None:
        return JSONResponse(status_code=503, content={"detail": "Model visuals are not available."})
    return payload


def _bounds(model, name: str) -> dict:
    lo = hi = None
    for m in model.model_fields[name].metadata:
        if isinstance(m, annotated_types.Ge):
            lo = m.ge
        elif isinstance(m, annotated_types.Le):
            hi = m.le
    return {"min": lo, "max": hi}


@router.get("/features/{mode}")
def features(mode: Literal["A", "B", "a", "b"], registry: ModelRegistry = Depends(get_registry)):
    mode = mode.upper()
    model = ModeBInputs if mode == "B" else ModeAInputs
    used_by = {d: set(registry.get(d, mode).features) for d in DISEASES}
    fields = []
    for name in input_field_names(mode):
        spec = FEATURE_SPECS[name]
        info = model.model_fields[name]
        enum_values = None
        for arg in getattr(info.annotation, "__args__", (info.annotation,)):
            if hasattr(arg, "__members__"):
                enum_values = [m.value for m in arg]
        fields.append(
            {
                "name": name,
                "label": spec.label,
                "unit": spec.unit,
                "required": name in REQUIRED_FIELDS,
                "allowed_values": enum_values,
                "hard_bounds": _bounds(model, name),
                "training_range": list(spec.training_range) if spec.training_range else None,
                "description": info.description,
                "used_by": {d: name in used_by[d] for d in DISEASES},
            }
        )
    return {"mode": mode, "fields": fields}


# ----------------------------------------------------------------------------- history
# History only needs the database, so it keeps working when the model registry is unavailable.
def _db(fn, *args):
    try:
        return fn(*args)
    except database.DB_ERRORS as exc:
        log.error("v2_history_db_error error=%s", type(exc).__name__)  # never log driver messages (may hold hosts)
        raise HistoryUnavailableError("V2 history storage is unavailable.") from None


@router.get("/history", response_model=HistoryList)
def list_history(
    limit: int = Query(20, ge=1, le=100),
    before_id: int | None = Query(None, ge=1),
    client_id: str = Depends(get_client_id),
):
    return _db(history.list_history, client_id, limit, before_id)


@router.get("/history/{submission_id}", response_model=HistoryDetail)
def get_history(submission_id: str, client_id: str = Depends(get_client_id)):
    detail = _db(history.get_submission, client_id, submission_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Submission {submission_id} not found.")
    return detail


@router.delete("/history/{submission_id}", response_model=HistoryDeleteResponse)
def delete_history_item(submission_id: str, client_id: str = Depends(get_client_id)):
    n = _db(history.delete_submission, client_id, submission_id)
    if n == 0:
        raise HTTPException(status_code=404, detail=f"Submission {submission_id} not found.")
    return HistoryDeleteResponse(deleted_rows=n, submission_id=submission_id)


@router.delete("/history", response_model=HistoryDeleteResponse)
def delete_all_history(confirm: bool = Query(False), client_id: str = Depends(get_client_id)):
    if not confirm:
        raise HTTPException(status_code=422, detail="Deleting all V2 history requires ?confirm=true.")
    return HistoryDeleteResponse(deleted_rows=_db(history.delete_all, client_id))

# ----------------------------------------------------------------------------- wearable import
WEARABLE_PATH = "/v2/wearable/summary"


@router.post(
    "/wearable/summary",
    response_model=WearableSummary,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "text/csv": {"schema": {"type": "string"}},
                "application/json": {"schema": WearableRecordsRequest.model_json_schema()},
            },
        }
    },
)
async def wearable_summary(request: Request):
    """Summarise a smartwatch export and suggest model inputs.

    Send the CSV export as ``text/csv`` or, from a live sensor bridge, ``{"records": [...]}`` as
    ``application/json``. Nothing is stored; the client decides which suggested inputs to apply.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    body = await request.body()
    try:
        if content_type == "application/json":
            from pydantic import ValidationError

            try:
                parsed = WearableRecordsRequest.model_validate_json(body)
            except ValidationError:
                raise wearable.WearableParseError("JSON body must be {\"records\": [{\"timestamp\", \"metric\", \"value\", ...}]}.")
            rows = [r.model_dump() for r in parsed.records]
            return wearable.summarize(rows, len(rows))
        if content_type in ("text/csv", "text/plain", "application/csv", "application/vnd.ms-excel"):
            try:
                text = body.decode("utf-8")
            except UnicodeDecodeError:
                raise wearable.WearableParseError("The file is not UTF-8 text.")
            rows, n = wearable.records_from_csv(text)
            return wearable.summarize(rows, n)
    except wearable.WearableParseError as exc:
        return JSONResponse(status_code=422, content={"error": "invalid_wearable_data", "message": str(exc), "details": []})
    return JSONResponse(
        status_code=415,
        content={"error": "unsupported_media_type", "message": "Send text/csv or application/json.", "details": []},
    )


# ----------------------------------------------------------------------------- lab report scanner
_PDF_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}


@router.post("/parse-lab-report", response_model=LabReportParse)
async def parse_lab_report(request: Request):
    """Extract Mode B lab values from a digital lab-report PDF, entirely in memory.

    The PDF is sent as the raw request body (Content-Type: application/pdf), not multipart: multipart
    parsing spools larger uploads to a temporary file on disk, which this endpoint must never do.
    Nothing is stored or forwarded; only the extracted numbers are returned for the user to review.
    """
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype and ctype not in _PDF_TYPES:
        raise HTTPException(status_code=415, detail="Please upload a PDF file.")
    declared = request.headers.get("content-length")
    limit = lab_parser.MAX_PDF_BYTES
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail="The PDF is larger than the 5 MB limit.")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise HTTPException(status_code=413, detail="The PDF is larger than the 5 MB limit.")
    raw = bytes(data)
    if b"%PDF-" not in raw[:1024]:
        raise HTTPException(status_code=415, detail="This file is not a PDF.")
    try:
        return await run_in_threadpool(lab_parser.parse_lab_report, raw)
    except lab_parser.PdfReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
