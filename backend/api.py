"""Local FastAPI service for uploaded-log reconstruction."""

from __future__ import annotations

import tempfile
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from reconstruction.algorithms.markov import MarkovReconstructor
from reconstruction.cli import _run_reconstruction, _training_windows
from reconstruction.data.corruption import make_corrupted_sample
from reconstruction.data.normalization import (
    CADETS_EVENT_MAP,
    CADETS_REVERSED_EVENT_TYPES,
    NormalizationError,
    iter_records,
    normalize_record,
)
from reconstruction.data.splitting import split_events
from reconstruction.evaluation.metrics import evaluate_reconstruction

if TYPE_CHECKING:
    from reconstruction.inference.exported_model import ExportedHybridModel


_ROOT = Path(__file__).resolve().parents[1]
_DEMO_DATASET = _ROOT / "datasets" / "samples" / "cadets_e3_official_2_sample.jsonl"
_MODEL_DIR = _ROOT / "reconstruction" / "models" / "v4"
_GRU_MODEL_DIR = _ROOT / "reconstruction" / "models" / "gru"
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_MAX_RECORDS = 5000
_ALGORITHMS = {"neural", "gru", "markov", "alignment", "graph", "hybrid", "combined"}
_STRATEGIES = {"none", "random", "continuous"}

app = FastAPI(
    title="Robust Cyber Attack Sequence Reconstruction API",
    version="1.0.0",
    description="CPU inference and controlled missing-event reconstruction.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _load_primary_model() -> ExportedHybridModel:
    from reconstruction.inference.exported_model import ExportedHybridModel

    return ExportedHybridModel.load(_MODEL_DIR)


@lru_cache(maxsize=1)
def _load_gru_model():
    from reconstruction.inference.gru_model import ExportedGRUEventTypeModel

    return ExportedGRUEventTypeModel.load(_GRU_MODEL_DIR)


def _require_primary_model() -> ExportedHybridModel:
    try:
        return _load_primary_model()
    except (ImportError, OSError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"The V4 model is unavailable in this environment: {error}",
        ) from error


def _serialize(event: Any) -> dict[str, Any]:
    return event.to_dict() if hasattr(event, "to_dict") else dict(event)


def _load_uploaded_events(
    content: bytes,
    filename: str,
    input_format: str,
) -> tuple[list[Any], dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".json", ".jsonl", ".ndjson", ".csv"}:
        raise HTTPException(
            status_code=415,
            detail="Upload a JSON, JSONL, NDJSON, or CSV event file (not a compressed archive).",
        )
    temp_path: Path | None = None
    valid_events = []
    rejected_events = 0
    records_read = 0
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)
        event_mappings = CADETS_EVENT_MAP if input_format == "cadets" else None
        reverse_types = (
            CADETS_REVERSED_EVENT_TYPES if input_format == "cadets" else ()
        )
        for index, record in enumerate(iter_records(temp_path)):
            records_read += 1
            if records_read > _MAX_RECORDS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploads are limited to {_MAX_RECORDS} records.",
                )
            try:
                event = normalize_record(
                    record,
                    index=index,
                    event_mappings=event_mappings,
                    reverse_event_types=reverse_types,
                )
            except NormalizationError:
                rejected_events += 1
                continue
            valid_events.append(event)
    except (OSError, NormalizationError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Could not parse event file: {error}") from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    if len(valid_events) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"Only {len(valid_events)} valid events were found; at least 3 are required.",
        )
    return valid_events, {
        "filename": Path(filename).name,
        "format": input_format,
        "records_read": records_read,
        "valid_events": len(valid_events),
        "rejected_events": rejected_events,
        "event_types": dict(Counter(event.event_type for event in valid_events)),
    }


def _execute_direct_reconstruction(
    events: list[Any],
    *,
    algorithm: str,
    gap_threshold: float,
    confidence_threshold: float,
) -> dict[str, Any]:
    ordered_events = sorted(
        events,
        key=lambda event: (float(event.timestamp), str(event.event_id)),
    )
    training_sequences = [ordered_events]
    markov = MarkovReconstructor().fit(training_sequences)
    start = time.perf_counter()
    model = (
        _require_primary_model()
        if algorithm in {"neural", "combined"}
        else None
    )
    gru_model = None
    if algorithm in {"gru", "combined"}:
        try:
            gru_model = _load_gru_model()
        except (ImportError, OSError) as error:
            raise HTTPException(
                status_code=503,
                detail=f"The GRU event-type model is unavailable: {error}",
            ) from error
    result, inference_seconds, peak_memory = _run_reconstruction(
        observed_events=ordered_events,
        training_sequences=training_sequences,
        markov=markov,
        method=algorithm,
        max_missing_events=2,
        beam_width=4,
        neural_model=model,
        gru_model=gru_model,
        model_gap_threshold=gap_threshold,
        confidence_threshold=confidence_threshold,
    )
    return {
        "mode": "direct",
        "ground_truth_available": False,
        "algorithm": algorithm,
        "model": (
            {
                "v4_experimental": model.metadata if model else None,
                "gru_event_type": gru_model.metadata if gru_model else None,
            }
            if algorithm in {"neural", "gru", "combined"}
            else None
        ),
        "model_diagnostics": dict(result.model_diagnostics),
        "model_gap_threshold": gap_threshold,
        "candidate_score_threshold": confidence_threshold,
        "reference_sequence": [],
        "corrupted_sequence": [_serialize(event) for event in ordered_events],
        "actual_withheld_events": [],
        "reconstructed_sequence": [
            _serialize(event) for event in result.reconstructed_events
        ],
        "predicted_missing_events": [
            _serialize(event) for event in result.inferred_events
        ],
        "metrics": None,
        "algorithm_comparison": [],
        "inference_time_seconds": inference_seconds,
        "peak_traced_python_memory_bytes": peak_memory,
        "elapsed_seconds": time.perf_counter() - start,
        "scores_are_calibrated_probabilities": False,
    }


def _execute_reconstruction(
    events: list[Any],
    *,
    algorithm: str,
    strategy: str,
    missing_ratio: float,
    seed: int,
    gap_threshold: float,
    confidence_threshold: float,
    include_comparison: bool = False,
) -> dict[str, Any]:
    partitions = split_events(events, seed=seed)
    training_events = partitions["train"]
    reference_events = partitions["test"]
    training_sequences = _training_windows(training_events, 64)
    if not training_sequences:
        raise HTTPException(
            status_code=422, detail="The training partition is too small to form a sequence."
        )
    markov = MarkovReconstructor().fit(training_sequences)
    corrupted = make_corrupted_sample(
        reference_events,
        strategy=strategy,
        missing_ratio=missing_ratio,
        seed=seed,
    )
    start = time.perf_counter()
    model_error = None
    model = None
    if include_comparison or algorithm in {"neural", "combined"}:
        try:
            model = _load_primary_model()
        except (ImportError, OSError) as error:
            if algorithm in {"neural", "combined"}:
                raise HTTPException(
                    status_code=503,
                    detail=f"The V4 model is unavailable in this environment: {error}",
                ) from error
            model_error = str(error)
    gru_model = None
    if include_comparison or algorithm in {"gru", "combined"}:
        try:
            gru_model = _load_gru_model()
        except (ImportError, OSError) as error:
            if algorithm in {"gru", "combined"}:
                raise HTTPException(
                    status_code=503,
                    detail=f"The GRU event-type model is unavailable: {error}",
                ) from error
            model_error = str(error)
    result, inference_seconds, peak_memory = _run_reconstruction(
        observed_events=corrupted.observed_events,
        training_sequences=training_sequences,
        markov=markov,
        method=algorithm,
        max_missing_events=0 if strategy == "none" else 2,
        beam_width=4,
        neural_model=model,
        gru_model=gru_model,
        model_gap_threshold=gap_threshold,
        confidence_threshold=confidence_threshold,
    )
    metrics = evaluate_reconstruction(
        reference_events,
        corrupted.observed_events,
        result.reconstructed_events,
        timestamp_tolerance_seconds=2.0,
    )
    algorithm_comparison = []
    if include_comparison:
        comparison_methods = (
            ["markov", "hybrid", "gru", "neural", "combined"]
            if model is not None and gru_model is not None
            else ["markov", "alignment", "graph", "hybrid"]
        )
        if algorithm not in comparison_methods:
            comparison_methods.append(algorithm)
        for comparison_method in comparison_methods:
            if comparison_method == algorithm:
                comparison_result = result
                comparison_time = inference_seconds
                comparison_memory = peak_memory
            else:
                comparison_gap_threshold = (
                    gap_threshold
                    if comparison_method == algorithm
                    else 0.01
                    if comparison_method == "combined"
                    else 0.5
                )
                (
                    comparison_result,
                    comparison_time,
                    comparison_memory,
                ) = _run_reconstruction(
                    observed_events=corrupted.observed_events,
                    training_sequences=training_sequences,
                    markov=markov,
                    method=comparison_method,
                    max_missing_events=0 if strategy == "none" else 2,
                    beam_width=4,
                    neural_model=model,
                    gru_model=gru_model,
                    model_gap_threshold=comparison_gap_threshold,
                    confidence_threshold=confidence_threshold,
                )
            comparison_metrics = evaluate_reconstruction(
                reference_events,
                corrupted.observed_events,
                comparison_result.reconstructed_events,
                timestamp_tolerance_seconds=2.0,
            )
            algorithm_comparison.append(
                {
                    "algorithm": comparison_method,
                    "predicted_count": len(comparison_result.inferred_events),
                    "metrics": comparison_metrics,
                    "inference_time_seconds": comparison_time,
                    "peak_traced_python_memory_bytes": comparison_memory,
                }
            )
    return {
                "mode": "evaluation",
                "ground_truth_available": True,
        "algorithm": algorithm,
        "model_error": model_error,
        "model": (
            {
                "v4_experimental": model.metadata if model else None,
                "gru_event_type": gru_model.metadata if gru_model else None,
            }
            if algorithm in {"neural", "gru", "combined"}
            else None
        ),
        "model_diagnostics": dict(result.model_diagnostics),
        "model_gap_threshold": gap_threshold,
        "candidate_score_threshold": confidence_threshold,
        "split_counts": {
            "train": len(training_events),
            "validation": len(partitions["validation"]),
            "test": len(reference_events),
        },
        "reference_sequence": [_serialize(event) for event in reference_events],
        "corrupted_sequence": [
            _serialize(event) for event in corrupted.observed_events
        ],
        "actual_withheld_events": [
            _serialize(event) for event in corrupted.withheld_events
        ],
        "reconstructed_sequence": [
            _serialize(event) for event in result.reconstructed_events
        ],
        "predicted_missing_events": [
            _serialize(event) for event in result.inferred_events
        ],
        "metrics": metrics,
        "algorithm_comparison": algorithm_comparison,
        "inference_time_seconds": inference_seconds,
        "peak_traced_python_memory_bytes": peak_memory,
        "elapsed_seconds": time.perf_counter() - start,
        "scores_are_calibrated_probabilities": False,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        model = _load_primary_model()
    except (ImportError, OSError) as error:
        return {
            "status": "degraded",
            "model": None,
            "model_error": str(error),
            "available_algorithms": ["markov", "alignment", "graph", "hybrid"],
            "device": "cpu",
        }
    try:
        gru_model = _load_gru_model()
    except (ImportError, OSError) as error:
        return {
            "status": "degraded",
            "model": model.metadata,
            "gru_model": None,
            "model_error": str(error),
            "available_algorithms": ["markov", "alignment", "graph", "hybrid", "neural"],
            "device": "cpu",
        }
    return {
        "status": "ok",
        "model": model.metadata,
        "gru_model": gru_model.metadata,
        "model_error": None,
        "available_algorithms": sorted(_ALGORITHMS),
        "device": "cpu",
    }


@app.get("/api/sample")
def sample_dataset() -> FileResponse:
    if not _DEMO_DATASET.is_file():
        raise HTTPException(status_code=404, detail="The bundled CADETS sample is missing.")
    return FileResponse(
        _DEMO_DATASET,
        media_type="application/x-ndjson",
        filename=_DEMO_DATASET.name,
    )


@app.post("/api/reconstruct")
async def reconstruct_upload(
    file: UploadFile = File(...),
    algorithm: str = Form("gru"),
    mode: str = Form("evaluation"),
    strategy: str = Form("random"),
    missing_ratio: float | None = Form(None),
    input_format: str = Form("normalized"),
    seed: int = Form(7),
    gap_threshold: float | None = Form(None),
    confidence_threshold: float = Form(0.3),
    include_comparison: bool = Form(False),
) -> dict[str, Any]:
    if algorithm not in _ALGORITHMS:
        raise HTTPException(status_code=422, detail="Unsupported reconstruction algorithm.")
    if mode not in {"direct", "evaluation"}:
        raise HTTPException(status_code=422, detail="mode must be direct or evaluation.")
    if input_format not in {"normalized", "cadets"}:
        raise HTTPException(status_code=422, detail="input_format must be normalized or cadets.")
    if gap_threshold is not None and not 0.0 <= gap_threshold <= 1.0:
        raise HTTPException(status_code=422, detail="gap_threshold must be between 0 and 1.")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise HTTPException(
            status_code=422,
            detail="confidence_threshold must be between 0 and 1.",
        )
    selected_gap_threshold = gap_threshold
    if selected_gap_threshold is None:
        selected_gap_threshold = 0.01 if algorithm == "combined" else 0.5

    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds the 20 MiB limit.")
    events, input_summary = _load_uploaded_events(
        content, file.filename or "events.jsonl", input_format
    )
    if mode == "direct":
        result = _execute_direct_reconstruction(
            events,
            algorithm=algorithm,
            gap_threshold=selected_gap_threshold,
            confidence_threshold=confidence_threshold,
        )
    else:
        if strategy not in _STRATEGIES:
            raise HTTPException(status_code=422, detail="Unsupported deletion strategy.")
        selected_missing_ratio = 0.2 if missing_ratio is None else missing_ratio
        if not 0.0 <= selected_missing_ratio <= 1.0:
            raise HTTPException(
                status_code=422, detail="missing_ratio must be between 0 and 1."
            )
        result = _execute_reconstruction(
            events,
            algorithm=algorithm,
            strategy=strategy,
            missing_ratio=selected_missing_ratio,
            seed=seed,
            gap_threshold=selected_gap_threshold,
            confidence_threshold=confidence_threshold,
            include_comparison=include_comparison,
        )
    result["input_summary"] = input_summary
    return result
