"""CPU inference adapter for a compatible exported hybrid model package."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from reconstruction.data.normalization import CADETS_EVENT_MAP
from reconstruction.graph.temporal_graph import (
    TemporalGraphScorer,
    TemporalProvenanceGraph,
    canonical_entity_type,
    event_types_compatible,
)


_GRAPH_FEATURE_ORDER = (
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "temporal_proximity",
    "entity_compatibility",
    "relationship_frequency",
)
_DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "v4"


class ModelPackageError(ValueError):
    """Raised when an exported model package is incomplete or incompatible."""


@dataclass(frozen=True)
class ModelSlotPrediction:
    event_type: str
    event_score: float
    event_type_probabilities: Mapping[str, float]
    source_type: str
    source_score: float
    source_type_probabilities: Mapping[str, float]
    destination_type: str
    destination_score: float
    destination_type_probabilities: Mapping[str, float]
    normalized_position: float


@dataclass(frozen=True)
class SequencePrediction:
    gap_detector_score: float
    predicted_count: int
    count_head_score: float
    slots: tuple[ModelSlotPrediction, ...]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ModelPackageError(f"{path.name} must contain a JSON object")
    return value


def _validate_vocabulary(name: str, vocabulary: Any) -> dict[str, int]:
    if not isinstance(vocabulary, dict) or not vocabulary:
        raise ModelPackageError(f"{name} must be a non-empty token-to-index object")
    if any(not isinstance(token, str) or type(index) is not int for token, index in vocabulary.items()):
        raise ModelPackageError(f"{name} must map string tokens to integer indices")
    if sorted(vocabulary.values()) != list(range(len(vocabulary))):
        raise ModelPackageError(f"{name} indices must be contiguous and start at zero")
    return vocabulary


def _load_architecture(source_path: Path) -> type[nn.Module]:
    module_name = f"_cyberattack_exported_{source_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ModelPackageError(f"cannot import model architecture from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    class_name = (
        "HybridReconstructionModelV4"
        if source_path.name == "model_source_v4.py"
        else "HybridReconstructionModel"
    )
    model_class = getattr(module, class_name, None)
    if not isinstance(model_class, type) or not issubclass(model_class, nn.Module):
        raise ModelPackageError(
            f"{source_path.name} must define {class_name}(nn.Module)"
        )
    return model_class


def _entity_token(entity_type: str, vocabulary: Mapping[str, int]) -> str:
    normalized = canonical_entity_type(entity_type)
    if normalized == "network" and "socket" in {
        token.casefold() for token in vocabulary
    }:
        return "socket"
    if normalized.casefold() in {token.casefold() for token in vocabulary}:
        return normalized
    return "UNKNOWN"


def _normalized_event_type(token: str) -> str:
    upper = token.upper()
    if upper in {"PAD", "UNKNOWN"}:
        return upper
    return CADETS_EVENT_MAP.get(upper, upper)


def _raw_event_type(event: Any) -> str | None:
    raw_event = _event_value(event, "raw_event")
    if not isinstance(raw_event, Mapping):
        return None
    datum = raw_event.get("datum")
    if not isinstance(datum, Mapping):
        return None
    for key, value in datum.items():
        if key.endswith(".Event") and isinstance(value, Mapping):
            event_type = value.get("type")
            return str(event_type) if event_type is not None else None
    return None


def _event_value(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name)
    return getattr(event, name, None)


class ExportedHybridModel:
    """Load the exported architecture and perform inference on CPU only.

    The export contains vocabularies but no preprocessing implementation. Input
    graph features therefore use the existing scorer's six outputs in the order
    documented by ``_GRAPH_FEATURE_ORDER``.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        model_dir: Path,
        config: Mapping[str, Any],
        event_vocabulary: Mapping[str, int],
        entity_vocabulary: Mapping[str, Mapping[str, int]],
        package_version: str,
        architecture_name: str,
    ) -> None:
        self.model = model.cpu().eval()
        self.model_dir = model_dir
        self.config = dict(config)
        self.event_vocabulary = dict(event_vocabulary)
        self.entity_vocabulary = {
            role: dict(vocabulary) for role, vocabulary in entity_vocabulary.items()
        }
        self._event_tokens = {index: token for token, index in event_vocabulary.items()}
        self._event_indices_by_normalized_type: dict[str, int] = {}
        self._event_index_by_casefold = {
            token.casefold(): index for token, index in event_vocabulary.items()
        }
        for token, index in event_vocabulary.items():
            normalized = _normalized_event_type(token)
            if normalized not in {"PAD", "UNKNOWN"}:
                self._event_indices_by_normalized_type.setdefault(normalized, index)
        self._entity_tokens = {
            role: {index: token for token, index in vocabulary.items()}
            for role, vocabulary in entity_vocabulary.items()
        }
        self._entity_indices_by_casefold = {
            role: {token.casefold(): index for token, index in vocabulary.items()}
            for role, vocabulary in entity_vocabulary.items()
        }
        self.package_version = package_version
        self.architecture_name = architecture_name

    @classmethod
    def load(cls, model_dir: Path | str = _DEFAULT_MODEL_DIR) -> "ExportedHybridModel":
        directory = Path(model_dir).resolve()
        if not (directory / "model_config_v4.json").is_file():
            raise ModelPackageError(
                f"{directory} is not a supported V4 model package"
            )
        config = _read_json(directory / "model_config_v4.json")
        event_vocabulary = _validate_vocabulary(
            "v4_event_vocabulary.json",
            _read_json(directory / "v4_event_vocabulary.json"),
        )
        entity_data = _read_json(directory / "v4_entity_type_vocabulary.json")
        entity_vocabulary = {
            role: _validate_vocabulary(f"entity_type_vocabulary.{role}", entity_data.get(role))
            for role in ("source", "destination")
        }

        vocabulary_sizes = config.get("vocab_sizes")
        if not isinstance(vocabulary_sizes, dict):
            raise ModelPackageError("model_config_v4.json is missing vocab_sizes")
        for name, vocabulary in (
            ("event", event_vocabulary),
            ("source", entity_vocabulary["source"]),
            ("destination", entity_vocabulary["destination"]),
        ):
            if vocabulary_sizes.get(name) != len(vocabulary):
                raise ModelPackageError(
                    f"{name} vocabulary has {len(vocabulary)} labels but the model "
                    f"expects {vocabulary_sizes.get(name)}"
                )
        required_config = (
            "embedding_dim",
            "graph_hidden_dim",
            "gru_hidden_dim",
            "max_missing",
        )
        if any(type(config.get(key)) is not int or config[key] < 1 for key in required_config):
            raise ModelPackageError(
                "model_config_v4.json must provide positive integer dimensions and max_missing"
            )

        source_path = directory / "model_source_v4.py"
        model_class = _load_architecture(source_path)
        model = model_class(
            vocab_sizes=vocabulary_sizes,
            embedding_dim=config["embedding_dim"],
            graph_hidden_dim=config["graph_hidden_dim"],
            gru_hidden_dim=config["gru_hidden_dim"],
            max_missing=config["max_missing"],
        )
        checkpoint = torch.load(
            directory / "reconstruction_model_v4.pth",
            map_location="cpu",
            weights_only=True,
        )
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        if not isinstance(checkpoint, Mapping) or not all(
            isinstance(key, str) and isinstance(value, Tensor)
            for key, value in checkpoint.items()
        ):
            raise ModelPackageError("checkpoint must contain a tensor state dictionary")
        model.load_state_dict(checkpoint, strict=True)
        return cls(
            model=model,
            model_dir=directory,
            config=config,
            event_vocabulary=event_vocabulary,
            entity_vocabulary=entity_vocabulary,
            package_version="V4",
            architecture_name="HybridReconstructionModelV4",
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_dir": str(self.model_dir),
            "version": self.package_version,
            "architecture": self.architecture_name,
            "device": "cpu",
            "training_data_note": "training provenance is not documented in this export",
            "preprocessing_note": (
                "The export contains no preprocessing functions or graph-feature "
                "schema; graph features use the existing scorer order."
            ),
            "graph_feature_order": list(_GRAPH_FEATURE_ORDER),
            "vocab_sizes": dict(self.config["vocab_sizes"]),
            "max_missing": self.config["max_missing"],
        }

    def predict(
        self,
        events: Sequence[Any],
        graph: TemporalProvenanceGraph,
        *,
        gap_threshold: float = 0.5,
        include_inactive_slots: bool = False,
    ) -> SequencePrediction:
        if not 0.0 <= gap_threshold <= 1.0:
            raise ValueError("gap_threshold must be between 0 and 1")
        if not events:
            return SequencePrediction(0.0, 0, 0.0, ())

        event_unknown = self._event_index_by_casefold.get("unknown")
        if event_unknown is None:
            raise ModelPackageError("event vocabulary must include UNKNOWN")
        source_unknown = self._entity_indices_by_casefold["source"].get("unknown")
        destination_unknown = self._entity_indices_by_casefold["destination"].get("unknown")
        if source_unknown is None or destination_unknown is None:
            raise ModelPackageError("source and destination vocabularies must include UNKNOWN")

        event_ids = []
        source_ids = []
        destination_ids = []
        graph_features = []
        scorer = TemporalGraphScorer(graph)
        for event in events:
            event_type = str(_event_value(event, "event_type")).upper()
            raw_type = _raw_event_type(event)
            raw_index = (
                self._event_index_by_casefold.get(raw_type.casefold())
                if raw_type is not None
                else None
            )
            normalized_type = _normalized_event_type(event_type)
            event_ids.append(
                raw_index
                if raw_index is not None
                else self._event_indices_by_normalized_type.get(
                    normalized_type, event_unknown
                )
            )

            source_type = str(_event_value(event, "source_type") or "UNKNOWN")
            source_token = _entity_token(
                source_type, self.entity_vocabulary["source"]
            )
            source_ids.append(
                self._entity_indices_by_casefold["source"].get(
                    source_token.casefold(), source_unknown
                )
            )
            destination_type = str(
                _event_value(event, "destination_type") or "UNKNOWN"
            )
            destination_token = _entity_token(
                destination_type,
                self.entity_vocabulary["destination"],
            )
            destination_ids.append(
                self._entity_indices_by_casefold["destination"].get(
                    destination_token.casefold(), destination_unknown
                )
            )

            timestamp = float(_event_value(event, "timestamp"))
            scores = scorer.score(
                event_type,
                str(_event_value(event, "source_id")),
                str(_event_value(event, "destination_id")),
                timestamp=timestamp,
                interval=(timestamp, timestamp),
            )
            graph_features.append([scores[name] for name in _GRAPH_FEATURE_ORDER])

        inputs = (
            torch.tensor([event_ids], dtype=torch.long, device="cpu"),
            torch.tensor([source_ids], dtype=torch.long, device="cpu"),
            torch.tensor([destination_ids], dtype=torch.long, device="cpu"),
            torch.tensor([graph_features], dtype=torch.float32, device="cpu"),
            torch.tensor([len(events)], dtype=torch.long, device="cpu"),
        )
        with torch.inference_mode():
            outputs = self.model(*inputs)

        gap_score = float(outputs["gap_prob"][0].item())
        count_distribution = torch.softmax(outputs["count_logits"][0], dim=-1)
        head_count = int(outputs["count_logits"][0].argmax().item())
        predicted_count = 0 if gap_score < gap_threshold else head_count
        count_score = float(count_distribution[predicted_count].item())
        slot_count = int(outputs["pred_events"].shape[1])
        if predicted_count > slot_count:
            raise ModelPackageError(
                f"model predicts {predicted_count} events but provides {slot_count} output slots"
            )

        slots = []
        returned_slot_count = slot_count if include_inactive_slots else predicted_count
        for slot in range(returned_slot_count):
            event_distribution = torch.softmax(outputs["pred_events"][0, slot], dim=-1)
            source_distribution = torch.softmax(outputs["pred_srcs"][0, slot], dim=-1)
            destination_distribution = torch.softmax(outputs["pred_dsts"][0, slot], dim=-1)
            event_index = int(event_distribution.argmax().item())
            source_index = int(source_distribution.argmax().item())
            destination_index = int(destination_distribution.argmax().item())
            event_type_probabilities: dict[str, float] = {}
            for index, probability in enumerate(event_distribution.tolist()):
                token = self._event_tokens.get(index, "UNKNOWN")
                normalized_type = _normalized_event_type(token)
                if normalized_type == "PAD":
                    continue
                event_type_probabilities[normalized_type] = (
                    event_type_probabilities.get(normalized_type, 0.0)
                    + float(probability)
                )

            def entity_type_probabilities(
                distribution: Tensor, tokens: Mapping[int, str]
            ) -> dict[str, float]:
                probabilities: dict[str, float] = {}
                for index, probability in enumerate(distribution.tolist()):
                    token = tokens.get(index, "UNKNOWN")
                    if token.casefold() == "pad":
                        continue
                    normalized_type = canonical_entity_type(token)
                    probabilities[normalized_type] = (
                        probabilities.get(normalized_type, 0.0)
                        + float(probability)
                    )
                return probabilities

            event_token = self._event_tokens.get(event_index, "UNKNOWN")
            event_type = _normalized_event_type(event_token)
            if event_type == "PAD":
                event_type = "UNKNOWN"
            source_type = self._entity_tokens["source"].get(
                source_index, "UNKNOWN"
            ).lower()
            destination_type = self._entity_tokens["destination"].get(
                destination_index, "UNKNOWN"
            ).lower()
            if source_type == "pad":
                source_type = "unknown"
            if destination_type == "pad":
                destination_type = "unknown"
            slots.append(
                ModelSlotPrediction(
                    event_type=event_type,
                    event_score=float(event_distribution[event_index].item()),
                    event_type_probabilities=event_type_probabilities,
                    source_type=source_type,
                    source_score=float(source_distribution[source_index].item()),
                    source_type_probabilities=entity_type_probabilities(
                        source_distribution, self._entity_tokens["source"]
                    ),
                    destination_type=destination_type,
                    destination_score=float(
                        destination_distribution[destination_index].item()
                    ),
                    destination_type_probabilities=entity_type_probabilities(
                        destination_distribution,
                        self._entity_tokens["destination"],
                    ),
                    normalized_position=float(
                        outputs["pred_positions"][0, slot].item()
                    ),
                )
            )
        return SequencePrediction(
            gap_detector_score=gap_score,
            predicted_count=predicted_count,
            count_head_score=count_score,
            slots=tuple(slots),
        )


def reconstruct_with_exported_model(
    observed_events: Sequence[Any],
    *,
    model: ExportedHybridModel,
    graph: TemporalProvenanceGraph | None = None,
    gap_threshold: float = 0.5,
):
    """Adapt sequence-level model predictions to the common result contract."""
    from reconstruction.inference.reconstruction import (
        UNKNOWN,
        GapResult,
        ReconstructionCandidate,
        ReconstructionResult,
    )

    ordered = sorted(
        observed_events,
        key=lambda event: (
            float(_event_value(event, "timestamp")),
            str(_event_value(event, "event_id")),
        ),
    )
    if len(ordered) < 2:
        return ReconstructionResult(tuple(ordered), tuple(ordered), (), "neural")

    observed_graph = graph or TemporalProvenanceGraph.from_events(ordered)
    prediction = model.predict(ordered, observed_graph, gap_threshold=gap_threshold)
    gap_candidates: list[list[ReconstructionCandidate]] = [
        [] for _ in range(len(ordered) - 1)
    ]
    selected_by_gap: list[list[ReconstructionCandidate]] = [
        [] for _ in range(len(ordered) - 1)
    ]

    for slot_index, slot in enumerate(
        prediction.slots[: prediction.predicted_count]
    ):
        if slot.event_type == "UNKNOWN":
            continue
        coordinate = min(
            float(len(ordered) - 1),
            max(0.0, slot.normalized_position * (len(ordered) - 1)),
        )
        gap_index = min(int(coordinate), len(ordered) - 2)
        fraction = coordinate - gap_index
        previous = ordered[gap_index]
        following = ordered[gap_index + 1]
        previous_timestamp = float(_event_value(previous, "timestamp"))
        following_timestamp = float(_event_value(following, "timestamp"))
        source_type = slot.source_type
        destination_type = slot.destination_type
        evidence = [
            "Exported hybrid model selected this sequence position",
            "Entity classifiers predict types only; exact entity IDs remain UNKNOWN",
        ]
        if not event_types_compatible(slot.event_type, source_type, destination_type):
            source_type = destination_type = "unknown"
            evidence.append("Incompatible endpoint types replaced with UNKNOWN")

        score = (
            prediction.gap_detector_score
            * prediction.count_head_score
            * slot.event_score
            * slot.source_score
            * slot.destination_score
        )
        candidate = ReconstructionCandidate(
            event_id=(
                f"inferred:{_event_value(previous, 'event_id')}:"
                f"{_event_value(following, 'event_id')}:neural:{slot_index}"
            ),
            event_type=slot.event_type,
            source_id=UNKNOWN,
            source_type=source_type,
            destination_id=UNKNOWN,
            destination_type=destination_type,
            estimated_timestamp=previous_timestamp
            + (following_timestamp - previous_timestamp) * fraction,
            score=score,
            component_scores={
                "gap_detector_score": prediction.gap_detector_score,
                "count_head_score": prediction.count_head_score,
                "event_head_score": slot.event_score,
                "source_type_head_score": slot.source_score,
                "destination_type_head_score": slot.destination_score,
                "position_head_output": slot.normalized_position,
            },
            supporting_evidence=tuple(evidence),
            status="inferred",
        )
        gap_candidates[gap_index].append(candidate)
        selected_by_gap[gap_index].append(candidate)

    reconstructed: list[Any] = [ordered[0]]
    gaps = []
    for index, (previous, following) in enumerate(zip(ordered, ordered[1:])):
        selected = sorted(
            selected_by_gap[index],
            key=lambda item: (
                item.estimated_timestamp
                if item.estimated_timestamp is not None
                else float(_event_value(following, "timestamp")),
                item.event_id,
            ),
        )
        no_event = ReconstructionCandidate(
            event_id="",
            event_type=None,
            source_id=UNKNOWN,
            source_type="unknown",
            destination_id=UNKNOWN,
            destination_type="unknown",
            estimated_timestamp=None,
            score=1.0 - prediction.gap_detector_score,
            component_scores={
                "gap_detector_score": prediction.gap_detector_score,
                "predicted_count": float(prediction.predicted_count),
            },
            supporting_evidence=("Sequence-level model did not assign an event to this interval",),
            status="no_event",
        )
        candidates = [no_event, *gap_candidates[index]]
        gaps.append(
            GapResult(
                previous_event_id=str(_event_value(previous, "event_id")),
                next_event_id=str(_event_value(following, "event_id")),
                candidates=tuple(candidates),
                selected=tuple(selected),
            )
        )
        reconstructed.extend(selected)
        reconstructed.append(following)

    return ReconstructionResult(
        observed_events=tuple(ordered),
        reconstructed_events=tuple(reconstructed),
        gaps=tuple(gaps),
        algorithm="neural",
    )
