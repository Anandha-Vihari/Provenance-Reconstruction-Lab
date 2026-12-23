"""Reproducible self-supervised deletion of provenance events."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class CorruptedSample:
    strategy: str
    observed_events: tuple[Any, ...]
    withheld_events: tuple[Any, ...]
    withheld_positions: tuple[int, ...]


def _value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def make_corrupted_sample(
    events: Sequence[Any],
    *,
    strategy: str = "random",
    missing_ratio: float = 0.2,
    seed: int = 0,
    event_types: Optional[set[str]] = None,
    entity_ids: Optional[set[str]] = None,
    max_block_size: Optional[int] = None,
) -> CorruptedSample:
    """Withhold selected records without mutating input events.

    ``relationship`` removes event records/edges just like random deletion; graph
    edge removal can therefore be evaluated against the same withheld targets.
    """
    valid_strategies = {
        "none",
        "random",
        "continuous",
        "relationship",
        "event_type",
        "entity",
    }
    if strategy not in valid_strategies:
        raise ValueError(f"unknown corruption strategy: {strategy}")
    if not 0 <= missing_ratio <= 1:
        raise ValueError("missing_ratio must be between 0 and 1")
    if max_block_size is not None and max_block_size < 1:
        raise ValueError("max_block_size must be positive")

    count = len(events)
    rng = random.Random(seed)
    eligible = list(range(count))
    if strategy == "none" or count == 0 or missing_ratio == 0:
        positions: list[int] = []
    else:
        desired_count = min(count, max(1, round(count * missing_ratio)))
        if strategy == "event_type":
            if not event_types:
                raise ValueError("event_types is required for event_type corruption")
            eligible = [
                i for i, event in enumerate(events)
                if str(_value(event, "event_type")) in event_types
            ]
            desired_count = min(desired_count, len(eligible))
            positions = rng.sample(eligible, desired_count)
        elif strategy == "entity":
            if not entity_ids:
                raise ValueError("entity_ids is required for entity corruption")
            eligible = [
                i for i, event in enumerate(events)
                if str(_value(event, "source_id")) in entity_ids
                or str(_value(event, "destination_id")) in entity_ids
            ]
            desired_count = min(desired_count, len(eligible))
            positions = rng.sample(eligible, desired_count)
        elif strategy == "continuous":
            block_size = desired_count
            if max_block_size is not None:
                block_size = min(block_size, max_block_size)
            start = rng.randrange(count - block_size + 1)
            positions = list(range(start, start + block_size))
        else:
            positions = rng.sample(eligible, desired_count)

    withheld_positions = tuple(sorted(positions))
    withheld_set = set(withheld_positions)
    return CorruptedSample(
        strategy=strategy,
        observed_events=tuple(
            event for index, event in enumerate(events) if index not in withheld_set
        ),
        withheld_events=tuple(events[index] for index in withheld_positions),
        withheld_positions=withheld_positions,
    )


def generate_corrupted_samples(
    events: Sequence[Any],
    *,
    strategies: Sequence[str] = ("random", "continuous", "relationship", "none"),
    missing_ratios: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
    samples_per_setting: int = 1,
    seed: int = 0,
) -> list[CorruptedSample]:
    """Generate variants with deterministic, distinct seeds for each setting."""
    if samples_per_setting < 1:
        raise ValueError("samples_per_setting must be positive")
    samples = []
    next_seed = seed
    for strategy in strategies:
        ratios = (0.0,) if strategy == "none" else missing_ratios
        for ratio in ratios:
            for _ in range(samples_per_setting):
                samples.append(
                    make_corrupted_sample(
                        events,
                        strategy=strategy,
                        missing_ratio=ratio,
                        seed=next_seed,
                    )
                )
                next_seed += 1
    return samples
