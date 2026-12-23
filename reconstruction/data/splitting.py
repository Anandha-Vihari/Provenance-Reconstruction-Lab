"""Leakage-aware trace or chronological splitting for reconstruction experiments."""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence


def _value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def split_events(
    events: Sequence[Any],
    *,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[Any]]:
    """Split by trace when every event has one; otherwise split chronologically.

    The three partitions are assigned before corruption. At least three events or
    distinct traces are required so each partition is non-empty.
    """
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios):
        raise ValueError("ratios must contain three positive values")
    total_ratio = sum(ratios)
    normalized_ratios = tuple(ratio / total_ratio for ratio in ratios)
    names = ("train", "validation", "test")

    trace_ids = [_value(event, "trace_id") for event in events]
    if events and all(trace_id is not None for trace_id in trace_ids):
        groups: dict[str, list[Any]] = {}
        for event, trace_id in zip(events, trace_ids):
            groups.setdefault(str(trace_id), []).append(event)
        if len(groups) < 3:
            raise ValueError("at least three distinct traces are required to split by trace")
        rng = random.Random(seed)
        shuffled_groups = list(groups.items())
        rng.shuffle(shuffled_groups)
        shuffled_groups.sort(key=lambda item: len(item[1]), reverse=True)

        result = {name: [] for name in names}
        target_sizes = [len(events) * ratio for ratio in normalized_ratios]
        for index, (_, group) in enumerate(shuffled_groups):
            empty_partitions = [
                i for i, name in enumerate(names) if not result[name]
            ]
            if empty_partitions:
                partition = empty_partitions[0]
            else:
                partition = min(
                    range(3),
                    key=lambda i: len(result[names[i]]) / target_sizes[i],
                )
            result[names[partition]].extend(group)
        return result

    if len(events) < 3:
        raise ValueError("at least three events are required for chronological splitting")
    ordered = sorted(
        events,
        key=lambda event: (
            float(_value(event, "timestamp")),
            str(_value(event, "event_id") or ""),
        ),
    )
    first = max(1, min(len(ordered) - 2, round(len(ordered) * normalized_ratios[0])))
    second_size = round(len(ordered) * normalized_ratios[1])
    second = max(first + 1, min(len(ordered) - 1, first + second_size))
    return {
        "train": ordered[:first],
        "validation": ordered[first:second],
        "test": ordered[second:],
    }
