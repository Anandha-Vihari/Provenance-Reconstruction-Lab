"""Event-level reconstruction metrics with explicit matching semantics."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def _levenshtein(left: Sequence[str], right: Sequence[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def evaluate_reconstruction(
    reference_events: Sequence[Any],
    observed_events: Sequence[Any],
    predicted_events: Sequence[Any],
    *,
    timestamp_tolerance_seconds: float = 2.0,
) -> dict[str, Any]:
    """Match predictions one-to-one by timestamp tolerance.

    Type and edge recovery are measured after matching, so detection metrics do
    not assume the event label or entity identities are already correct.
    """
    if timestamp_tolerance_seconds < 0:
        raise ValueError("timestamp_tolerance_seconds cannot be negative")
    missing_truth = [
        event
        for event in reference_events
        if str(_value(event, "event_id")) not in {
            str(_value(item, "event_id")) for item in observed_events
        }
    ]
    predictions = [
        event
        for event in predicted_events
        if _value(event, "status") == "inferred"
        or getattr(event, "status", None) == "inferred"
    ]
    unmatched = set(range(len(missing_truth)))
    matches = []
    for prediction in predictions:
        choices = []
        for index in unmatched:
            truth = missing_truth[index]
            time_delta = abs(
                float(_value(prediction, "estimated_timestamp") or _value(prediction, "timestamp"))
                - float(_value(truth, "timestamp"))
            )
            if time_delta <= timestamp_tolerance_seconds:
                choices.append((time_delta, index))
        if choices:
            _, matched_index = min(choices)
            unmatched.remove(matched_index)
            matches.append((prediction, missing_truth[matched_index]))

    tp, fp, fn = len(matches), len(predictions) - len(matches), len(missing_truth) - len(matches)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    type_correct = sum(
        str(_value(predicted, "event_type")).upper()
        == str(_value(truth, "event_type")).upper()
        for predicted, truth in matches
    )
    edge_correct = sum(
        str(_value(predicted, "event_type")).upper()
        == str(_value(truth, "event_type")).upper()
        and str(_value(predicted, "source_id"))
        == str(_value(truth, "source_id"))
        and str(_value(predicted, "destination_id"))
        == str(_value(truth, "destination_id"))
        for predicted, truth in matches
    )
    exact_event_correct = sum(
        str(_value(predicted, "event_type")).upper()
        == str(_value(truth, "event_type")).upper()
        and str(_value(predicted, "source_id"))
        == str(_value(truth, "source_id"))
        and str(_value(predicted, "destination_id"))
        == str(_value(truth, "destination_id"))
        and abs(
            float(_value(predicted, "estimated_timestamp")
                  or _value(predicted, "timestamp"))
            - float(_value(truth, "timestamp"))
        ) <= timestamp_tolerance_seconds
        for predicted, truth in matches
    )
    predicted_signatures = [
        str(_value(event, "event_type")).upper()
        for event in predicted_events
    ]
    reference_signatures = [
        str(_value(event, "event_type")).upper()
        for event in reference_events
    ]
    return {
        "missing_event_precision": precision,
        "missing_event_recall": recall,
        "missing_event_f1": f1,
        "event_type_accuracy": type_correct / len(matches) if matches else 0.0,
        "source_recovery_accuracy": (
            sum(
                str(_value(pred, "source_id"))
                == str(_value(truth, "source_id"))
                for pred, truth in matches
            )
            / len(matches)
            if matches else 0.0
        ),
        "destination_recovery_accuracy": (
            sum(
                str(_value(pred, "destination_id"))
                == str(_value(truth, "destination_id"))
                for pred, truth in matches
            )
            / len(matches)
            if matches else 0.0
        ),
        "exact_event_recovery_accuracy": (
            exact_event_correct / len(matches) if matches else 0.0
        ),
        "edge_recovery_precision": edge_correct / len(predictions) if predictions else 0.0,
        "edge_recovery_recall": edge_correct / len(missing_truth) if missing_truth else 0.0,
        "edge_recovery_f1": (
            2
            * (edge_correct / len(predictions) if predictions else 0.0)
            * (edge_correct / len(missing_truth) if missing_truth else 0.0)
            / (
                (edge_correct / len(predictions) if predictions else 0.0)
                + (edge_correct / len(missing_truth) if missing_truth else 0.0)
            )
            if edge_correct and missing_truth and predictions else 0.0
        ),
        "sequence_edit_distance": _levenshtein(
            reference_signatures, predicted_signatures
        ),
        "matching": {
            "rule": "one-to-one closest timestamp within tolerance; event type and endpoint accuracy scored separately",
            "timestamp_tolerance_seconds": timestamp_tolerance_seconds,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        },
    }
