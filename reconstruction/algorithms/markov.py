"""First-order Markov event-transition baseline for candidate gap scoring."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence


NO_EVENT = None


def _event_type(event: Any) -> str:
    if isinstance(event, str):
        return event
    if isinstance(event, Mapping):
        return str(event["event_type"])
    return str(event.event_type)


@dataclass(frozen=True)
class GapCandidate:
    event_type: Optional[str]
    score: float


class MarkovReconstructor:
    """A smoothed first-order transition model with an explicit no-event option.

    Candidate scores are geometric means of transition probabilities and are
    ranking scores, not calibrated probabilities of forensic truth.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.vocabulary: set[str] = set()
        self.transitions: Counter[tuple[str, str]] = Counter()
        self.outgoing: Counter[str] = Counter()
        self.fitted = False

    def fit(self, sequences: Iterable[Sequence[Any]]) -> "MarkovReconstructor":
        self.vocabulary.clear()
        self.transitions.clear()
        self.outgoing.clear()
        for sequence in sequences:
            types = [_event_type(event) for event in sequence]
            self.vocabulary.update(types)
            for current, following in zip(types, types[1:]):
                self.transitions[current, following] += 1
                self.outgoing[current] += 1
        if not self.vocabulary:
            raise ValueError("training sequences contain no events")
        self.fitted = True
        return self

    def transition_probability(self, current: str, following: str) -> float:
        if not self.fitted:
            raise RuntimeError("fit must be called before scoring")
        vocabulary_size = max(1, len(self.vocabulary))
        return (
            self.transitions[current, following] + self.alpha
        ) / (
            self.outgoing[current] + self.alpha * vocabulary_size
        )

    def score_gap(
        self,
        previous_event: Optional[str],
        next_event: Optional[str],
        *,
        top_k: Optional[int] = None,
    ) -> list[GapCandidate]:
        """Rank possible single-event insertions and no insertion for one gap."""
        if not self.fitted:
            raise RuntimeError("fit must be called before scoring")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        candidates: list[GapCandidate] = []
        if previous_event is not None and next_event is not None:
            candidates.append(
                GapCandidate(
                    NO_EVENT,
                    self.transition_probability(previous_event, next_event),
                )
            )
        for candidate in sorted(self.vocabulary):
            parts = []
            if previous_event is not None:
                parts.append(self.transition_probability(previous_event, candidate))
            if next_event is not None:
                parts.append(self.transition_probability(candidate, next_event))
            if parts:
                candidates.append(
                    GapCandidate(candidate, math.exp(sum(math.log(p) for p in parts) / len(parts)))
                )
        candidates.sort(
            key=lambda item: (
                item.score,
                item.event_type is None,
                item.event_type or "",
            ),
            reverse=True,
        )
        return candidates if top_k is None else candidates[:top_k]
