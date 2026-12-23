"""Command-line tools for real-log reconstruction and controlled experiments."""

from __future__ import annotations

import argparse
import csv
import json
import time
import tracemalloc
from collections import Counter
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Any, Sequence

from reconstruction.algorithms.markov import MarkovReconstructor
from reconstruction.data.adapters.cadets import CadetsLoadReport, load_cadets_events
from reconstruction.data.corruption import make_corrupted_sample
from reconstruction.data.normalization import (
    CADETS_EVENT_MAP,
    NormalizationError,
    ProvenanceEvent,
    iter_records,
    normalize_record,
)
from reconstruction.data.splitting import split_events
from reconstruction.evaluation.metrics import evaluate_reconstruction
from reconstruction.graph.temporal_graph import TemporalProvenanceGraph
from reconstruction.inference.reconstruction import reconstruct


_METHODS = ("markov", "alignment", "graph", "hybrid")
_ALGORITHMS = (*_METHODS, "neural", "gru", "combined")


def _read_events(
    input_path: Path,
    *,
    input_format: str,
    limit_events: int,
) -> tuple[list[ProvenanceEvent], dict[str, Any]]:
    if limit_events < 3:
        raise ValueError("--limit-events must be at least 3")
    is_archive = input_path.name.endswith((".tar.gz", ".tgz"))
    if input_format == "cadets" or (input_format == "auto" and is_archive):
        report: CadetsLoadReport = load_cadets_events(
            input_path, max_valid_events=limit_events
        )
        return list(report.events), {
            "dataset": "DARPA CADETS E3 CDM18",
            "raw_event_records": report.raw_event_records,
            "valid_events": report.valid_events,
            "rejected_events": report.rejected_events,
            "rejection_reasons": report.rejection_reasons,
            "unique_entities": report.unique_entities,
            "supported_event_types": report.supported_event_types,
            "entity_type_records": report.entity_type_counts,
            "source_path": report.source_path,
        }

    events = []
    rejected = 0
    records_read = 0
    for index, record in enumerate(iter_records(input_path)):
        records_read += 1
        try:
            event = normalize_record(
                record,
                index=index,
                event_mappings=CADETS_EVENT_MAP
                if input_format == "cadets"
                else None,
            )
        except NormalizationError:
            rejected += 1
            continue
        events.append(event)
        if len(events) >= limit_events:
            break
    if len(events) < 3:
        raise NormalizationError(
            f"only {len(events)} valid events found; at least 3 are required"
        )
    return events, {
        "dataset": "normalized provenance records",
        "records_read": records_read,
        "valid_events": len(events),
        "rejected_events": rejected,
        "unique_entities": {
            "process": len(
                {
                    event.source_id
                    for event in events
                    if event.source_type == "process"
                }
                | {
                    event.destination_id
                    for event in events
                    if event.destination_type == "process"
                }
            ),
            "file": len(
                {
                    event.source_id
                    for event in events
                    if event.source_type == "file"
                }
                | {
                    event.destination_id
                    for event in events
                    if event.destination_type == "file"
                }
            ),
            "network": len(
                {
                    event.source_id
                    for event in events
                    if event.source_type in {"network", "socket", "netflow"}
                }
                | {
                    event.destination_id
                    for event in events
                    if event.destination_type in {"network", "socket", "netflow"}
                }
            ),
        },
        "supported_event_types": dict(Counter(event.event_type for event in events)),
        "source_path": str(input_path),
    }


def _training_windows(events: Sequence[Any], window_size: int) -> list[list[Any]]:
    return [
        list(events[index : index + window_size])
        for index in range(0, len(events), window_size)
        if len(events[index : index + window_size]) >= 2
    ]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    flattened = []
    for row in rows:
        flattened.append(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list, tuple))
                else value
                for key, value in row.items()
            }
        )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)


def _run_reconstruction(
    *,
    observed_events: Sequence[Any],
    training_sequences: Sequence[Sequence[Any]],
    markov: MarkovReconstructor,
    method: str,
    max_missing_events: int,
    beam_width: int,
    neural_model: Any = None,
    gru_model: Any = None,
    model_gap_threshold: float = 0.5,
    confidence_threshold: float = 0.3,
) -> tuple[Any, float, int]:
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    graph_events = [
        event
        for sequence in training_sequences
        for event in sequence
    ] + list(observed_events)
    graph = TemporalProvenanceGraph.from_events(graph_events)
    tracemalloc.start()
    start = time.perf_counter()
    if method == "neural":
        if neural_model is None:
            raise ValueError("the neural algorithm requires an exported model package")
        from reconstruction.inference.exported_model import (
            reconstruct_with_exported_model,
        )

        result = reconstruct_with_exported_model(
            observed_events,
            model=neural_model,
            graph=graph,
            gap_threshold=model_gap_threshold,
        )
    elif method == "gru":
        if gru_model is None:
            raise ValueError("the GRU algorithm requires the GRU event-type package")
        recent_types = [
            str(event.event_type).upper()
            for event in observed_events[-5:]
        ]
        gru_prediction = gru_model.predict(recent_types)
        result = reconstruct(
            observed_events,
            markov=markov,
            training_sequences=training_sequences,
            graph=graph,
            algorithm="gru",
            max_missing_events=max_missing_events,
            beam_width=beam_width,
            insertion_threshold=confidence_threshold,
            gru_type_scores=gru_prediction.event_type_probabilities,
        )
        result = dataclass_replace(
            result,
            model_diagnostics={
                "gru_top_event_type": gru_prediction.top_event_type,
                "gru_top_probability": gru_prediction.top_probability,
                "gru_sequence_length": gru_model.config["seq_len"],
                "candidate_score_threshold": confidence_threshold,
                "gru_confidence_is_not_gap_probability": True,
            },
        )
    elif method == "combined":
        if neural_model is None:
            raise ValueError("the combined algorithm requires an exported model package")
        if gru_model is None:
            raise ValueError("the combined algorithm requires the GRU event-type package")
        prediction = neural_model.predict(
            observed_events,
            graph,
            gap_threshold=model_gap_threshold,
            include_inactive_slots=True,
        )
        type_refinement_active = (
            prediction.gap_detector_score >= model_gap_threshold
            and bool(prediction.slots)
        )
        neural_type_scores = None
        if type_refinement_active:
            slot = prediction.slots[0]
            neural_type_scores = {
                "event": slot.event_type_probabilities,
                "source": slot.source_type_probabilities,
                "destination": slot.destination_type_probabilities,
            }
        gru_prediction = gru_model.predict(
            [str(event.event_type).upper() for event in observed_events[-5:]]
        )
        result = reconstruct(
            observed_events,
            markov=markov,
            training_sequences=training_sequences,
            graph=graph,
            algorithm="combined",
            max_missing_events=max_missing_events,
            beam_width=beam_width,
            insertion_threshold=confidence_threshold,
            neural_type_scores=neural_type_scores,
            neural_gap_score=prediction.gap_detector_score,
            gru_type_scores=gru_prediction.event_type_probabilities,
        )
        result = dataclass_replace(
            result,
            model_diagnostics={
                "v4_gap_detector_score": prediction.gap_detector_score,
                "v4_gap_threshold": model_gap_threshold,
                "v4_count_head_prediction": prediction.predicted_count,
                "v4_count_head_score": prediction.count_head_score,
                "v4_type_refinement_active": type_refinement_active,
                "gru_top_event_type": gru_prediction.top_event_type,
                "gru_top_probability": gru_prediction.top_probability,
                "gru_sequence_length": gru_model.config["seq_len"],
                "candidate_score_threshold": confidence_threshold,
                "candidate_scores_are_probabilities": False,
            },
        )
    else:
        result = reconstruct(
            observed_events,
            markov=markov,
            training_sequences=training_sequences,
            graph=graph,
            algorithm=method,
            max_missing_events=max_missing_events,
            beam_width=beam_width,
        )
    duration = time.perf_counter() - start
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, duration, peak_memory


def run_experiments(
    events: Sequence[Any],
    *,
    output_dir: Path,
    test_event_count: int = 60,
    history_window_size: int = 64,
    beam_width: int = 4,
    max_missing_events: int = 2,
    seed: int = 7,
) -> dict[str, Any]:
    """Run held-out random/continuous deletion experiments across four baselines."""
    partitions = split_events(events, seed=seed)
    training_events = partitions["train"]
    test_events = partitions["test"]
    if len(test_events) < 3:
        raise ValueError("held-out chronological test partition must contain >= 3 events")
    test_events = test_events[:test_event_count]
    training_sequences = _training_windows(training_events, history_window_size)
    if not training_sequences:
        raise ValueError("training partition is too small to form an event sequence")
    markov = MarkovReconstructor().fit(training_sequences)

    scenarios = [
        ("none", 0.0, seed),
        *(("random", ratio, seed + index) for index, ratio in enumerate((0.1, 0.2, 0.3, 0.4, 0.5), 1)),
        ("continuous", 0.2, seed + 100),
    ]
    rows = []
    examples = []
    from reconstruction.inference.exported_model import ExportedHybridModel
    from reconstruction.inference.gru_model import ExportedGRUEventTypeModel

    neural_model = ExportedHybridModel.load(
        Path(__file__).resolve().parent / "models" / "v4"
    )
    gru_model = ExportedGRUEventTypeModel.load(
        Path(__file__).resolve().parent / "models" / "gru"
    )
    experiment_methods = ("markov", "hybrid", "neural", "gru", "combined")
    for strategy, ratio, scenario_seed in scenarios:
        corrupted = make_corrupted_sample(
            test_events,
            strategy=strategy,
            missing_ratio=ratio,
            seed=scenario_seed,
        )
        for method in experiment_methods:
            effective_max_missing = (
                0 if strategy == "none" else max_missing_events
            )
            result, inference_seconds, peak_memory_bytes = _run_reconstruction(
                observed_events=corrupted.observed_events,
                training_sequences=training_sequences,
                markov=markov,
                method=method,
                max_missing_events=effective_max_missing,
                beam_width=beam_width,
                neural_model=neural_model,
                gru_model=gru_model,
            )
            metrics = evaluate_reconstruction(
                test_events,
                corrupted.observed_events,
                result.reconstructed_events,
                timestamp_tolerance_seconds=2.0,
            )
            row = {
                "strategy": strategy,
                "missing_ratio": ratio,
                "method": method,
                "reference_event_count": len(test_events),
                "observed_event_count": len(corrupted.observed_events),
                "withheld_event_count": len(corrupted.withheld_events),
                "predicted_event_count": len(result.inferred_events),
                "inference_time_seconds": inference_seconds,
                "peak_traced_python_memory_bytes": peak_memory_bytes,
                **metrics,
            }
            rows.append(row)
            if method == "hybrid":
                examples.append(
                    {
                        "strategy": strategy,
                        "missing_ratio": ratio,
                        "original_reference_sequence": [
                            event.to_dict() for event in test_events
                        ],
                        "corrupted_observed_sequence": [
                            event.to_dict() for event in corrupted.observed_events
                        ],
                        "reconstructed_sequence": [
                            item.to_dict()
                            if hasattr(item, "to_dict")
                            else item.__dict__
                            for item in result.reconstructed_events
                        ],
                        "actual_withheld_events": [
                            event.to_dict() for event in corrupted.withheld_events
                        ],
                        "predicted_missing_events": [
                            candidate.to_dict() for candidate in result.inferred_events
                        ],
                    }
                )
    report = {
        "dataset": "real input records; chronological split before corruption",
        "split_counts": {
            "train": len(training_events),
            "validation": len(partitions["validation"]),
            "test": len(partitions["test"]),
            "test_events_evaluated": len(test_events),
        },
        "training_sequences": len(training_sequences),
        "history_event_count": sum(map(len, training_sequences)),
        "matching_rule": "one-to-one closest timestamp within 2 seconds; label/entity recovery reported separately",
        "scores_are_calibrated_probabilities": False,
        "metrics": rows,
        "examples": examples,
    }
    _write_json(output_dir / "experiment_report.json", report)
    _write_csv(output_dir / "experiment_metrics.csv", rows)
    return report


def _stats(args: argparse.Namespace) -> int:
    events, metadata = _read_events(
        args.input, input_format=args.format, limit_events=args.limit_events
    )
    graph = TemporalProvenanceGraph.from_events(events)
    metadata.update(
        {
            "loaded_event_count": len(events),
            "graph_nodes": graph.node_count,
            "graph_edges": graph.edge_count,
            "entity_types_in_events": dict(
                Counter(
                    [
                        event.source_type for event in events
                    ]
                    + [event.destination_type for event in events]
                )
            ),
        }
    )
    print(json.dumps(metadata, indent=2))
    return 0


def _experiment(args: argparse.Namespace) -> int:
    events, metadata = _read_events(
        args.input, input_format=args.format, limit_events=args.limit_events
    )
    report = run_experiments(
        events,
        output_dir=args.output_dir,
        test_event_count=args.test_events,
        history_window_size=args.history_window_size,
        beam_width=args.beam_width,
        max_missing_events=args.max_missing_events,
        seed=args.seed,
    )
    report["input_summary"] = metadata
    _write_json(args.output_dir / "experiment_report.json", report)
    compact = [
        {
            key: row[key]
            for key in (
                "strategy",
                "missing_ratio",
                "method",
                "missing_event_precision",
                "missing_event_recall",
                "missing_event_f1",
                "event_type_accuracy",
                "source_recovery_accuracy",
                "destination_recovery_accuracy",
                "exact_event_recovery_accuracy",
                "sequence_edit_distance",
                "inference_time_seconds",
                "peak_traced_python_memory_bytes",
            )
        }
        for row in report["metrics"]
    ]
    print(json.dumps({"input_summary": metadata, "metrics": compact}, indent=2))
    return 0


def _run(args: argparse.Namespace) -> int:
    events, metadata = _read_events(
        args.input, input_format=args.format, limit_events=args.limit_events
    )
    partitions = split_events(events, seed=args.seed)
    test_events = partitions["test"]
    training_sequences = _training_windows(
        partitions["train"], args.history_window_size
    )
    model = MarkovReconstructor().fit(training_sequences)
    neural_model = None
    gru_model = None
    if args.algorithm in {"neural", "combined"}:
        from reconstruction.inference.exported_model import ExportedHybridModel

        neural_model = ExportedHybridModel.load(args.model_dir)
    if args.algorithm in {"gru", "combined"}:
        from reconstruction.inference.gru_model import ExportedGRUEventTypeModel

        gru_model = ExportedGRUEventTypeModel.load(args.gru_model_dir)
    model_gap_threshold = args.model_gap_threshold
    if model_gap_threshold is None:
        model_gap_threshold = 0.01 if args.algorithm == "combined" else 0.5
    corrupted = make_corrupted_sample(
        test_events,
        strategy=args.strategy,
        missing_ratio=args.missing_ratio,
        seed=args.seed,
    )
    effective_max_missing = (
        0 if args.strategy == "none" else args.max_missing_events
    )
    result, duration, peak_memory = _run_reconstruction(
        observed_events=corrupted.observed_events,
        training_sequences=training_sequences,
        markov=model,
        method=args.algorithm,
        max_missing_events=effective_max_missing,
        beam_width=args.beam_width,
        neural_model=neural_model,
        gru_model=gru_model,
        model_gap_threshold=model_gap_threshold,
        confidence_threshold=args.confidence_threshold,
    )
    metrics = evaluate_reconstruction(
        test_events,
        corrupted.observed_events,
        result.reconstructed_events,
        timestamp_tolerance_seconds=2.0,
    )
    payload = {
        "source": metadata,
        "algorithm": args.algorithm,
        "model": (
            neural_model.metadata
            if neural_model is not None
            else gru_model.metadata
            if gru_model is not None
            else None
        ),
        "model_gap_threshold": model_gap_threshold,
        "candidate_score_threshold": args.confidence_threshold,
        "strategy": args.strategy,
        "missing_ratio": args.missing_ratio,
        "scores_are_calibrated_probabilities": False,
        "inference_time_seconds": duration,
        "peak_traced_python_memory_bytes": peak_memory,
        "reference_events": [event.to_dict() for event in test_events],
        "corrupted_events": [event.to_dict() for event in corrupted.observed_events],
        "withheld_events": [event.to_dict() for event in corrupted.withheld_events],
        "evaluation": metrics,
        **result.to_dict(),
    }
    _write_json(args.output, payload)
    _write_csv(
        args.output.with_suffix(".csv"),
        [
            {
                "event_id": _event_value(event, "event_id"),
                "timestamp": _event_value(event, "timestamp")
                or _event_value(event, "estimated_timestamp"),
                "source_id": _event_value(event, "source_id"),
                "event_type": _event_value(event, "event_type"),
                "destination_id": _event_value(event, "destination_id"),
                "status": _event_value(event, "status"),
                "score": _event_value(event, "score"),
                "supporting_evidence": _event_value(event, "supporting_evidence"),
            }
            for event in result.reconstructed_events
        ],
    )
    print(
        json.dumps(
            {
                "output_json": str(args.output),
                "output_csv": str(args.output.with_suffix(".csv")),
                "observed_events": len(corrupted.observed_events),
                "withheld_events": len(corrupted.withheld_events),
                "inferred_events": len(result.inferred_events),
                "missing_event_precision": metrics["missing_event_precision"],
                "missing_event_recall": metrics["missing_event_recall"],
                "missing_event_f1": metrics["missing_event_f1"],
                "event_type_accuracy": metrics["event_type_accuracy"],
                "edge_recovery_f1": metrics["edge_recovery_f1"],
                "inference_time_seconds": duration,
                "peak_traced_python_memory_bytes": peak_memory,
            },
            indent=2,
        )
    )
    return 0


def _event_value(event: Any, name: str) -> Any:
    if isinstance(event, dict):
        return event.get(name)
    return getattr(event, name, None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cyberattack-reconstruct")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_input(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("input", type=Path)
        subparser.add_argument(
            "--format", choices=("auto", "cadets", "normalized"), default="auto"
        )
        subparser.add_argument("--limit-events", type=int, default=1000)

    stats_parser = subparsers.add_parser("stats", help="normalize and summarize log events")
    add_input(stats_parser)
    stats_parser.set_defaults(handler=_stats)

    run_parser = subparsers.add_parser("run", help="corrupt and reconstruct a held-out sequence")
    add_input(run_parser)
    run_parser.add_argument("--algorithm", choices=_ALGORITHMS, default="hybrid")
    run_parser.add_argument(
        "--strategy",
        choices=("none", "random", "continuous", "relationship"),
        default="random",
    )
    run_parser.add_argument("--missing-ratio", type=float, default=0.2)
    run_parser.add_argument("--max-missing-events", type=int, default=2)
    run_parser.add_argument("--beam-width", type=int, default=4)
    run_parser.add_argument("--history-window-size", type=int, default=64)
    run_parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "v4",
        help="compatible exported model package directory (neural or combined algorithm)",
    )
    run_parser.add_argument(
        "--gru-model-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "gru",
        help="bundled GRU event-type model package directory",
    )
    run_parser.add_argument(
        "--model-gap-threshold",
        type=float,
        default=None,
        help="V4 gap-head gate (defaults to 0.5 for neural and 0.01 for combined)",
    )
    run_parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="minimum uncalibrated candidate score for combined-mode insertions",
    )
    run_parser.add_argument("--seed", type=int, default=7)
    run_parser.add_argument("--output", type=Path, default=Path("results/reconstruction.json"))
    run_parser.set_defaults(handler=_run)

    experiment_parser = subparsers.add_parser(
        "experiment", help="compare baselines on held-out, artificially incomplete logs"
    )
    add_input(experiment_parser)
    experiment_parser.add_argument("--test-events", type=int, default=60)
    experiment_parser.add_argument("--history-window-size", type=int, default=64)
    experiment_parser.add_argument("--max-missing-events", type=int, default=2)
    experiment_parser.add_argument("--beam-width", type=int, default=4)
    experiment_parser.add_argument("--seed", type=int, default=7)
    experiment_parser.add_argument(
        "--output-dir", type=Path, default=Path("results/reconstruction")
    )
    experiment_parser.set_defaults(handler=_experiment)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, NormalizationError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
