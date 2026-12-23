"""Candidate generation and bounded beam-search reconstruction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

from reconstruction.algorithms.markov import MarkovReconstructor
from reconstruction.algorithms.sequence_alignment import needleman_wunsch
from reconstruction.graph.temporal_graph import (
    TemporalGraphScorer,
    TemporalProvenanceGraph,
    canonical_entity_type,
    event_types_compatible,
)


UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ReconstructionCandidate:
    event_id: str
    event_type: Optional[str]
    source_id: str
    source_type: str
    destination_id: str
    destination_type: str
    estimated_timestamp: Optional[float]
    score: float
    component_scores: Mapping[str, float]
    supporting_evidence: tuple[str, ...]
    status: str
    raw_event: Optional[Mapping[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GapResult:
    previous_event_id: str
    next_event_id: str
    candidates: tuple[ReconstructionCandidate, ...]
    selected: tuple[ReconstructionCandidate, ...]


@dataclass(frozen=True)
class ReconstructionResult:
    observed_events: tuple[Any, ...]
    reconstructed_events: tuple[Any, ...]
    gaps: tuple[GapResult, ...]
    algorithm: str
    model_diagnostics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def inferred_events(self) -> tuple[ReconstructionCandidate, ...]:
        return tuple(
            event
            for event in self.reconstructed_events
            if isinstance(event, ReconstructionCandidate)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "observed_count": len(self.observed_events),
            "inferred_count": len(self.inferred_events),
            "model_diagnostics": dict(self.model_diagnostics),
            "observed_events": [_to_dict(event) for event in self.observed_events],
            "reconstructed_events": [_to_dict(event) for event in self.reconstructed_events],
            "gaps": [
                {
                    "previous_event_id": gap.previous_event_id,
                    "next_event_id": gap.next_event_id,
                    "candidates": [candidate.to_dict() for candidate in gap.candidates],
                    "selected": [candidate.to_dict() for candidate in gap.selected],
                }
                for gap in self.gaps
            ],
        }


def _to_dict(event: Any) -> dict[str, Any]:
    if isinstance(event, ReconstructionCandidate):
        return event.to_dict()
    if hasattr(event, "to_dict"):
        return event.to_dict()
    return dict(event) if isinstance(event, Mapping) else asdict(event)


def _value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


def _type(event: Any) -> str:
    return str(_value(event, "event_type")).upper()


def _entity(event: Any, name: str, type_name: str) -> tuple[str, str]:
    entity_id = _value(event, name)
    entity_type = _value(event, type_name)
    return (
        str(entity_id) if entity_id is not None else UNKNOWN,
        str(entity_type) if entity_type else "unknown",
    )


def _relative_score(score: float, maximum: float) -> float:
    return max(0.0, min(1.0, score / maximum)) if maximum > 0 else 0.0


def _alignment_gap_events(
    previous: Any,
    following: Any,
    histories: Sequence[Sequence[Any]],
) -> list[tuple[Any, float]]:
    """Align short training-history windows anchored by both boundary types."""
    extracted: list[tuple[Any, float]] = []
    query = [previous, following]
    for history in histories:
        if not history:
            continue
        for start, event in enumerate(history):
            if _type(event) != _type(previous):
                continue
            for end in range(start + 1, min(len(history), start + 9)):
                if _type(history[end]) != _type(following):
                    continue
                window = history[start : end + 1]
                alignment = needleman_wunsch(window, query)
                previous_column = None
                next_column = None
                for column, aligned_query in enumerate(alignment.query):
                    if aligned_query is None:
                        continue
                    if previous_column is None and _type(aligned_query) == _type(previous):
                        previous_column = column
                    elif previous_column is not None and _type(aligned_query) == _type(following):
                        next_column = column
                        break
                if previous_column is None or next_column is None:
                    continue
                between = [
                    item
                    for item in alignment.reference[previous_column + 1 : next_column]
                    if item is not None
                ]
                if between:
                    score = _relative_score(alignment.score, 4.0)
                    extracted.extend((item, score) for item in between[:6])
                break
    return extracted


class CandidateGenerator:
    """Create ranked event and no-event candidates using observed graph context."""

    def __init__(
        self,
        *,
        markov: MarkovReconstructor,
        training_sequences: Sequence[Sequence[Any]],
        graph: TemporalProvenanceGraph,
        algorithm: str = "hybrid",
        max_entity_candidates: int = 12,
        insertion_penalty: float = 0.1,
        neural_type_scores: Mapping[str, Mapping[str, float]] | None = None,
        neural_gap_score: float | None = None,
        neural_weight: float = 0.15,
        gru_type_scores: Mapping[str, float] | None = None,
        gru_weight: float = 0.20,
    ) -> None:
        if algorithm not in {"markov", "alignment", "graph", "hybrid", "gru", "combined"}:
            raise ValueError(f"unsupported algorithm: {algorithm}")
        if max_entity_candidates < 1:
            raise ValueError("max_entity_candidates must be positive")
        if not 0 <= insertion_penalty < 1:
            raise ValueError("insertion_penalty must be in [0, 1)")
        if not 0 <= neural_weight <= 1:
            raise ValueError("neural_weight must be in [0, 1]")
        if not 0 <= gru_weight <= 1:
            raise ValueError("gru_weight must be in [0, 1]")
        if neural_gap_score is not None and not 0 <= neural_gap_score <= 1:
            raise ValueError("neural_gap_score must be in [0, 1]")
        if neural_type_scores is not None:
            for head_scores in neural_type_scores.values():
                if any(not 0 <= score <= 1 for score in head_scores.values()):
                    raise ValueError("neural type scores must be in [0, 1]")
        self.markov = markov
        self.training_sequences = training_sequences
        self.graph = graph
        self.graph_scorer = TemporalGraphScorer(graph)
        self.algorithm = algorithm
        self.max_entity_candidates = max_entity_candidates
        self.insertion_penalty = insertion_penalty
        self.neural_type_scores = neural_type_scores
        self.neural_gap_score = neural_gap_score
        self.neural_weight = neural_weight
        self.gru_type_scores = gru_type_scores
        self.gru_weight = gru_weight

    def _neural_type_score(
        self,
        event_type: str,
        source_type: str,
        destination_type: str,
    ) -> tuple[float | None, dict[str, float]]:
        if self.neural_type_scores is None:
            return None, {}
        event_score = self.neural_type_scores.get("event", {}).get(event_type.upper())
        if event_score is None:
            return None, {}
        components = {"v4_event_type": event_score}
        factors = [event_score]
        for head, entity_type in (
            ("source", source_type),
            ("destination", destination_type),
        ):
            normalized_type = canonical_entity_type(entity_type)
            if normalized_type == "unknown":
                continue
            type_score = self.neural_type_scores.get(head, {}).get(normalized_type)
            if type_score is not None:
                components[f"v4_{head}_type"] = type_score
                factors.append(type_score)
        if any(score == 0 for score in factors):
            return 0.0, components
        return math.exp(sum(math.log(score) for score in factors) / len(factors)), components

    def _entity_pairs(self, previous: Any, following: Any) -> list[tuple[str, str, str, str]]:
        observed_pairs = []
        graph = self.graph.graph
        node_ids = sorted(graph.nodes)
        source_id, source_type = _entity(previous, "source_id", "source_type")
        previous_destination, previous_destination_type = _entity(
            previous, "destination_id", "destination_type"
        )
        next_source, next_source_type = _entity(following, "source_id", "source_type")
        destination_id, destination_type = _entity(
            following, "destination_id", "destination_type"
        )
        # Prefer identities on the two observed boundaries. These are safer
        # forensic candidates than UNKNOWN and preserve exact source/destination
        # relationships when the missing event occurs between a known pair.
        if source_id != UNKNOWN and destination_id != UNKNOWN:
            observed_pairs.append(
                (source_id, source_type, destination_id, destination_type)
            )
        for source, source_entity_type in (
            (source_id, source_type),
            (previous_destination, previous_destination_type),
            (next_source, next_source_type),
        ):
            for destination, destination_entity_type in (
                (destination_id, destination_type),
                (next_source, next_source_type),
                (previous_destination, previous_destination_type),
            ):
                if source != UNKNOWN and destination != UNKNOWN:
                    observed_pairs.append(
                        (source, source_entity_type, destination, destination_entity_type)
                    )

        known_nodes = sorted(
            node_ids,
            key=lambda node: (-graph.degree(node), node),
        )[: self.max_entity_candidates]
        if source_id == UNKNOWN and next_source != UNKNOWN:
            known_nodes = [
                node for node in known_nodes
                if canonical_entity_type(graph.nodes[node].get("entity_type", "unknown"))
                == canonical_entity_type(next_source_type)
            ]
        if destination_id == UNKNOWN and previous_destination != UNKNOWN:
            # Include context endpoint pairs first; fallback remains type-aware.
            pass
        for source in known_nodes:
            source_type = graph.nodes[source].get("entity_type", "unknown")
            for destination in known_nodes:
                destination_type = graph.nodes[destination].get("entity_type", "unknown")
                if source != destination:
                    observed_pairs.append((source, source_type, destination, destination_type))

        unique = {}
        for pair in observed_pairs:
            unique[pair[:3]] = pair
        return list(unique.values())

    def _historical_candidates(
        self, previous: Any, following: Any
    ) -> dict[str, tuple[Any, float]]:
        result: dict[str, tuple[Any, float]] = {}
        matches = _alignment_gap_events(previous, following, self.training_sequences)
        for event, score in matches:
            event_type = _type(event)
            old = result.get(event_type)
            if old is None or score > old[1]:
                result[event_type] = (event, score)
        return result

    def generate(
        self,
        previous: Any,
        following: Any,
        *,
        top_k: int = 12,
    ) -> list[ReconstructionCandidate]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        previous_type, following_type = _type(previous), _type(following)
        previous_timestamp = float(_value(previous, "timestamp"))
        following_timestamp = float(_value(following, "timestamp"))
        if following_timestamp < previous_timestamp:
            raise ValueError("events must be ordered by timestamp")
        interval = (previous_timestamp, following_timestamp)
        midpoint = sum(interval) / 2.0
        markov_scores = {
            item.event_type: item.score
            for item in self.markov.score_gap(previous_type, following_type)
        }
        historical = self._historical_candidates(previous, following)
        entity_pairs = self._entity_pairs(previous, following)

        candidate_types = set(self.markov.vocabulary)
        candidate_types.update(historical)
        for source, _, destination, _ in entity_pairs:
            candidate_types.update(self.graph_scorer.candidate_types(source, destination))
        candidate_types.discard(None)
        event_candidates = []
        for event_type in sorted(candidate_types):
            historical_event, alignment_score = historical.get(event_type, (None, 0.0))
            markov_score = _relative_score(markov_scores.get(event_type, 0.0), 1.0)
            graph_scores = []
            selected_pair = None
            for source, source_type, destination, destination_type in entity_pairs:
                scores = self.graph_scorer.score(
                    event_type,
                    source,
                    destination,
                    timestamp=midpoint,
                    interval=interval,
                )
                structural_values = [
                    value
                    for name, value in scores.items()
                    if name != "entity_compatibility"
                ]
                graph_score = sum(structural_values) / len(structural_values)
                graph_scores.append((graph_score, scores, source, source_type, destination, destination_type))
            if graph_scores:
                selected_pair = max(graph_scores, key=lambda item: item[0])

            if historical_event is not None:
                candidate_source = UNKNOWN
                candidate_source_type = "unknown"
                candidate_destination = UNKNOWN
                candidate_destination_type = "unknown"

                # Preserve the exact observed boundary relationship before
                # substituting historical entity identities.
                for pair_source, pair_source_type, pair_destination, pair_destination_type in entity_pairs:
                    if pair_source != UNKNOWN and pair_destination != UNKNOWN and event_types_compatible(
                        event_type,
                        pair_source_type,
                        pair_destination_type,
                    ):
                        candidate_source = pair_source
                        candidate_source_type = pair_source_type
                        candidate_destination = pair_destination
                        candidate_destination_type = pair_destination_type
                        break

                if candidate_source == UNKNOWN or candidate_destination == UNKNOWN:
                    candidate_source = str(_value(historical_event, "source_id") or UNKNOWN)
                    candidate_source_type = str(_value(historical_event, "source_type") or "unknown")
                    candidate_destination = str(
                        _value(historical_event, "destination_id") or UNKNOWN
                    )
                    candidate_destination_type = str(
                        _value(historical_event, "destination_type") or "unknown"
                    )
                    if candidate_source not in self.graph.graph:
                        candidate_source, candidate_source_type = UNKNOWN, "unknown"
                    if candidate_destination not in self.graph.graph:
                        candidate_destination, candidate_destination_type = UNKNOWN, "unknown"
            elif selected_pair is not None:
                _, _, candidate_source, candidate_source_type, candidate_destination, candidate_destination_type = selected_pair
            else:
                candidate_source, candidate_source_type = UNKNOWN, "unknown"
                candidate_destination, candidate_destination_type = UNKNOWN, "unknown"

            if not event_types_compatible(
                event_type, candidate_source_type, candidate_destination_type
            ):
                continue

            graph_component = selected_pair[1] if selected_pair else {
                "common_neighbors": 0.0,
                "jaccard": 0.0,
                "adamic_adar": 0.0,
                "temporal_proximity": 0.0,
                "entity_compatibility": 0.0,
                "relationship_frequency": 0.0,
            }
            temporal_score = 1.0 if following_timestamp > previous_timestamp else 0.0
            components = {
                "markov": markov_score,
                "alignment": alignment_score,
                "graph": sum(
                    value
                    for name, value in graph_component.items()
                    if name != "entity_compatibility"
                )
                / (len(graph_component) - 1),
                "temporal": temporal_score,
            }
            if self.algorithm == "markov":
                score = components["markov"]
            elif self.algorithm == "alignment":
                score = components["alignment"]
            elif self.algorithm == "graph":
                score = components["graph"]
            else:
                score = (
                    0.4 * components["markov"]
                    + 0.3 * components["alignment"]
                    + 0.2 * components["graph"]
                    + 0.1 * components["temporal"]
                )
            component_scores = dict(components)
            if self.neural_gap_score is not None:
                component_scores["v4_gap_detector_score"] = self.neural_gap_score
                component_scores["v4_type_refinement_active"] = 0.0
            if self.algorithm == "combined":
                neural_score, neural_components = self._neural_type_score(
                    event_type,
                    candidate_source_type,
                    candidate_destination_type,
                )
                if neural_score is not None:
                    component_scores.update(neural_components)
                    component_scores["v4_type_score"] = neural_score
                    component_scores["base_hybrid_score"] = score
                    score = (
                        (1.0 - self.neural_weight) * score
                        + self.neural_weight * neural_score
                    )
                    component_scores["v4_type_refinement_active"] = 1.0
            if self.algorithm in {"gru", "combined"} and self.gru_type_scores is not None:
                gru_score = self.gru_type_scores.get(event_type.upper())
                if gru_score is not None:
                    component_scores["gru_event_type_score"] = gru_score
                    component_scores["base_hybrid_score"] = (
                        component_scores.get("base_hybrid_score", score)
                    )
                    score = (
                        (1.0 - self.gru_weight) * score
                        + self.gru_weight * gru_score
                    )
                    component_scores["gru_type_refinement_active"] = 1.0
            score *= 1.0 - self.insertion_penalty
            if "v4_type_score" in component_scores:
                component_scores["combined_score"] = score
            evidence = []
            if components["markov"] > 0:
                evidence.append("Markov transition compatibility")
            if components["alignment"] > 0:
                evidence.append("Training-history sequence alignment")
            if components["graph"] > 0:
                evidence.append("Observed temporal graph structure")
            evidence.append("Timestamp lies between the observed boundary events")
            if component_scores.get("v4_type_refinement_active"):
                evidence.append(
                    "V4 sequence-level event/entity type scores reranked this candidate"
                )
            elif self.neural_gap_score is not None:
                evidence.append(
                    "V4 type refinement was inactive; the baseline hybrid score was used"
                )
            if component_scores.get("gru_type_refinement_active"):
                evidence.append(
                    "GRU event-type probabilities reranked this candidate"
                )
            if self.algorithm == "combined":
                evidence.append("Candidate score is uncalibrated and is not a probability")
            if candidate_source == UNKNOWN or candidate_destination == UNKNOWN:
                evidence.append("Exact entity identity is not supported; UNKNOWN retained")
            event_candidates.append(
                ReconstructionCandidate(
                    event_id=(
                        f"inferred:{_value(previous, 'event_id')}:"
                        f"{_value(following, 'event_id')}:{event_type}"
                    ),
                    event_type=event_type,
                    source_id=candidate_source,
                    source_type=candidate_source_type,
                    destination_id=candidate_destination,
                    destination_type=candidate_destination_type,
                    estimated_timestamp=midpoint,
                    score=score,
                    component_scores={
                        **component_scores,
                        **{
                            f"graph_{name}": value
                            for name, value in graph_component.items()
                        },
                    },
                    supporting_evidence=tuple(dict.fromkeys(evidence)),
                    status="inferred",
                    raw_event=_value(historical_event, "raw_event")
                    if historical_event is not None
                    else None,
                )
            )

        direct_transition = self.markov.transition_probability(
            previous_type, following_type
        )
        no_event_score = (
            max(0.0, min(1.0, direct_transition))
            if self.algorithm in {"markov", "hybrid", "gru", "combined"}
            else 0.3
        )
        no_event = ReconstructionCandidate(
            event_id="",
            event_type=None,
            source_id=UNKNOWN,
            source_type="unknown",
            destination_id=UNKNOWN,
            destination_type="unknown",
            estimated_timestamp=None,
            score=no_event_score,
            component_scores={"no_event_transition": no_event_score},
            supporting_evidence=("Direct observed-event transition is plausible",),
            status="no_event",
        )
        event_candidates.sort(key=lambda candidate: (-candidate.score, candidate.event_type or ""))
        return [no_event] + event_candidates[:top_k]


def _beam_search_gap(
    generator: CandidateGenerator,
    previous: Any,
    following: Any,
    *,
    max_missing_events: int,
    beam_width: int,
    insertion_threshold: float,
) -> tuple[list[ReconstructionCandidate], list[ReconstructionCandidate]]:
    candidates = generator.generate(previous, following, top_k=max(beam_width * 3, 6))
    no_event = candidates[0]
    event_candidates = [item for item in candidates[1:] if item.score >= insertion_threshold]
    beam: list[tuple[tuple[ReconstructionCandidate, ...], float, str]] = [((), 0.0, _type(previous))]
    completed: list[tuple[tuple[ReconstructionCandidate, ...], float]] = [
        ((), math.log(max(no_event.score, 1e-12)))
    ]
    for _ in range(max_missing_events):
        expanded = []
        for sequence, accumulated, last_type in beam:
            for candidate in event_candidates:
                transition = (
                    generator.markov.transition_probability(
                        last_type, str(candidate.event_type)
                    )
                    if sequence
                    and generator.algorithm in {"markov", "hybrid", "gru", "combined"}
                    else 1.0
                )
                next_type = str(candidate.event_type)
                score = accumulated + math.log(max(candidate.score, 1e-12)) + math.log(
                    max(transition, 1e-12)
                )
                expanded.append((sequence + (candidate,), score, next_type))
        if not expanded:
            break
        expanded.sort(
            key=lambda item: (
                -item[1],
                tuple(candidate.event_type or "" for candidate in item[0]),
            )
        )
        beam = expanded[:beam_width]
        for sequence, score, _ in beam:
            completed.append((sequence, score / max(1, len(sequence))))
    completed.sort(
        key=lambda item: (
            -item[1],
            len(item[0]),
            tuple(candidate.event_type or "" for candidate in item[0]),
        )
    )
    selected_sequence = completed[0][0]
    # Keep one-event decoding conservative: no-event wins exact score ties.
    if not selected_sequence or (
        len(selected_sequence) == 1
        and selected_sequence[0].score <= no_event.score
    ):
        selected_sequence = ()
    return candidates, list(selected_sequence)


def _filter_combined_candidates(
    candidates: Sequence[ReconstructionCandidate],
    *,
    interval_start: float,
    interval_end: float,
) -> list[ReconstructionCandidate]:
    filtered = []
    seen_signatures = set()
    for candidate in candidates:
        signature = (
            (candidate.event_type or "").upper(),
            candidate.source_id,
            candidate.destination_id,
        )
        if (
            candidate.event_type is None
            or candidate.estimated_timestamp is None
            or not interval_start < candidate.estimated_timestamp < interval_end
            or not event_types_compatible(
                candidate.event_type,
                candidate.source_type,
                candidate.destination_type,
            )
            or signature in seen_signatures
        ):
            continue
        seen_signatures.add(signature)
        filtered.append(candidate)
    return filtered


def reconstruct(
    observed_events: Sequence[Any],
    *,
    markov: MarkovReconstructor,
    training_sequences: Sequence[Sequence[Any]],
    graph: Optional[TemporalProvenanceGraph] = None,
    algorithm: str = "hybrid",
    max_missing_events: int = 2,
    beam_width: int = 5,
    insertion_threshold: float = 0.0,
    insertion_penalty: float = 0.1,
    neural_type_scores: Mapping[str, Mapping[str, float]] | None = None,
    neural_gap_score: float | None = None,
    neural_weight: float = 0.15,
    gru_type_scores: Mapping[str, float] | None = None,
    gru_weight: float = 0.20,
) -> ReconstructionResult:
    """Reconstruct events between observed timestamps without adding them to input."""
    if max_missing_events < 0:
        raise ValueError("max_missing_events cannot be negative")
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    if not 0 <= insertion_threshold <= 1:
        raise ValueError("insertion_threshold must be in [0, 1]")
    ordered = sorted(
        observed_events,
        key=lambda event: (float(_value(event, "timestamp")), str(_value(event, "event_id"))),
    )
    if len(ordered) < 2:
        return ReconstructionResult(tuple(ordered), tuple(ordered), (), algorithm)
    graph_events = ordered
    if graph is None:
        graph_events = [
            event
            for sequence in training_sequences
            for event in sequence
        ] + ordered
    observed_graph = graph or TemporalProvenanceGraph.from_events(graph_events)
    generator = CandidateGenerator(
        markov=markov,
        training_sequences=training_sequences,
        graph=observed_graph,
        algorithm=algorithm,
        insertion_penalty=insertion_penalty,
        neural_type_scores=neural_type_scores,
        neural_gap_score=neural_gap_score,
        neural_weight=neural_weight,
        gru_type_scores=gru_type_scores,
        gru_weight=gru_weight,
    )
    reconstructed: list[Any] = [ordered[0]]
    gap_results = []
    for previous, following in zip(ordered, ordered[1:]):
        if max_missing_events == 0:
            candidates = generator.generate(previous, following)
            selected = []
        else:
            candidates, selected = _beam_search_gap(
                generator,
                previous,
                following,
                max_missing_events=max_missing_events,
                beam_width=beam_width,
                insertion_threshold=insertion_threshold,
            )
        interval_start = float(_value(previous, "timestamp"))
        interval_end = float(_value(following, "timestamp"))
        if algorithm == "combined":
            selected = _filter_combined_candidates(
                selected,
                interval_start=interval_start,
                interval_end=interval_end,
            )
        selected = [
            replace(
                item,
                event_id=(
                    f"inferred:{_value(previous, 'event_id')}:"
                    f"{_value(following, 'event_id')}:{index}"
                ),
                estimated_timestamp=interval_start
                + (interval_end - interval_start) * (index / (len(selected) + 1)),
            )
            for index, item in enumerate(selected, start=1)
        ]
        gap_results.append(
            GapResult(
                previous_event_id=str(_value(previous, "event_id")),
                next_event_id=str(_value(following, "event_id")),
                candidates=tuple(candidates),
                selected=tuple(selected),
            )
        )
        reconstructed.extend(selected)
        reconstructed.append(following)
    return ReconstructionResult(
        observed_events=tuple(ordered),
        reconstructed_events=tuple(reconstructed),
        gaps=tuple(gap_results),
        algorithm=algorithm,
    )
