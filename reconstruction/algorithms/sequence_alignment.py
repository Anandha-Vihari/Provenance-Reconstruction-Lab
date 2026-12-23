"""Needleman-Wunsch alignment and training-only historical sequence retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence


def _event_type(event: Any) -> str:
    if isinstance(event, str):
        return event
    if isinstance(event, Mapping):
        return str(event["event_type"])
    return str(event.event_type)


@dataclass(frozen=True)
class Alignment:
    score: float
    reference: tuple[Optional[Any], ...]
    query: tuple[Optional[Any], ...]


@dataclass(frozen=True)
class HistoricalMatch:
    sequence_index: int
    alignment_score: float
    missing_events: tuple[Any, ...]


@lru_cache(maxsize=20000)
def _alignment_path(
    reference_types: tuple[str, ...],
    query_types: tuple[str, ...],
    match_score: float,
    mismatch_score: float,
    gap_score: float,
) -> tuple[float, tuple[tuple[Optional[int], Optional[int]], ...]]:
    rows = len(reference_types) + 1
    columns = len(query_types) + 1
    scores = [[0.0] * columns for _ in range(rows)]
    traceback = [[""] * columns for _ in range(rows)]
    for i in range(1, rows):
        scores[i][0] = i * gap_score
        traceback[i][0] = "up"
    for j in range(1, columns):
        scores[0][j] = j * gap_score
        traceback[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, columns):
            diagonal = scores[i - 1][j - 1] + (
                match_score
                if reference_types[i - 1] == query_types[j - 1]
                else mismatch_score
            )
            up = scores[i - 1][j] + gap_score
            left = scores[i][j - 1] + gap_score
            best = max(diagonal, up, left)
            scores[i][j] = best
            traceback[i][j] = (
                "diagonal" if best == diagonal else "up" if best == up else "left"
            )

    path: list[tuple[Optional[int], Optional[int]]] = []
    i, j = len(reference_types), len(query_types)
    while i or j:
        direction = traceback[i][j]
        if direction == "diagonal":
            path.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif direction == "up":
            path.append((i - 1, None))
            i -= 1
        elif direction == "left":
            path.append((None, j - 1))
            j -= 1
        else:
            raise RuntimeError("alignment traceback is incomplete")
    return scores[-1][-1], tuple(reversed(path))


def needleman_wunsch(
    reference: Sequence[Any],
    query: Sequence[Any],
    *,
    match_score: float = 2.0,
    mismatch_score: float = -1.0,
    gap_score: float = -1.0,
) -> Alignment:
    """Globally align two sequences using event-type identity as the match key."""
    score, path = _alignment_path(
        tuple(_event_type(event) for event in reference),
        tuple(_event_type(event) for event in query),
        match_score,
        mismatch_score,
        gap_score,
    )
    aligned_reference = [
        reference[index] if index is not None else None
        for index, _ in path
    ]
    aligned_query = [
        query[index] if index is not None else None
        for _, index in path
    ]

    return Alignment(
        score=score,
        reference=tuple(aligned_reference),
        query=tuple(aligned_query),
    )


def _jaccard_shortlist(
    query: Sequence[Any], histories: Sequence[Sequence[Any]], limit: int
) -> list[int]:
    query_types = {_event_type(event) for event in query}
    scored = []
    for index, history in enumerate(histories):
        history_types = {_event_type(event) for event in history}
        union = query_types | history_types
        similarity = len(query_types & history_types) / len(union) if union else 1.0
        scored.append((similarity, index))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [index for _, index in scored[:limit]]


def retrieve_historical_candidates(
    query: Sequence[Any],
    training_sequences: Sequence[Sequence[Any]],
    *,
    top_k: int = 5,
    shortlist_size: int = 50,
    match_score: float = 2.0,
    mismatch_score: float = -1.0,
    gap_score: float = -1.0,
) -> list[HistoricalMatch]:
    """Align only against supplied training histories and return reference gaps.

    Callers must split traces/scenarios before invoking retrieval so evaluation
    traces never enter this function's history index.
    """
    if top_k < 1 or shortlist_size < 1:
        raise ValueError("top_k and shortlist_size must be positive")
    indexes = _jaccard_shortlist(
        query, training_sequences, min(shortlist_size, len(training_sequences))
    )
    matches = []
    for index in indexes:
        reference = training_sequences[index]
        alignment = needleman_wunsch(
            reference,
            query,
            match_score=match_score,
            mismatch_score=mismatch_score,
            gap_score=gap_score,
        )
        missing = tuple(
            ref_event
            for ref_event, query_event in zip(alignment.reference, alignment.query)
            if ref_event is not None and query_event is None
        )
        matches.append(HistoricalMatch(index, alignment.score, missing))
    matches.sort(key=lambda match: (-match.alignment_score, match.sequence_index))
    return matches[:top_k]
