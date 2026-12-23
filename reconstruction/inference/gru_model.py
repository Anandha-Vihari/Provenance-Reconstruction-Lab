from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from reconstruction.data.normalization import CADETS_EVENT_MAP


DEFAULT_GRU_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "gru"


class GRUModelPackageError(ValueError):
    pass


@dataclass(frozen=True)
class GRUTypePrediction:
    event_type_probabilities: Mapping[str, float]
    top_event_type: str
    top_probability: float


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _raw_event_type(event_type: str) -> str:
    normalized = str(event_type).upper()
    for raw_type, normalized_type in CADETS_EVENT_MAP.items():
        if normalized_type == normalized:
            return raw_type
    return f"EVENT_{normalized}"


def _normalized_event_type(raw_type: str) -> str:
    if raw_type.upper() in CADETS_EVENT_MAP:
        return CADETS_EVENT_MAP[raw_type.upper()]
    return raw_type.upper().replace("EVENT_", "")


class ExportedGRUEventTypeModel:
    def __init__(
        self,
        *,
        model: nn.Module,
        model_dir: Path,
        config: Mapping[str, object],
        vocabulary: Sequence[str],
    ) -> None:
        self.model = model.cpu().eval()
        self.model_dir = model_dir
        self.config = dict(config)
        self.vocabulary = tuple(vocabulary)
        self.token_to_index = {
            token: index for index, token in enumerate(self.vocabulary)
        }
        self.pad_index = self.token_to_index["<PAD>"]
        self.mask_index = self.token_to_index["<MASK>"]
        self.unknown_index = self.token_to_index["<UNK>"]

    @classmethod
    def load(cls, model_dir: Path | str = DEFAULT_GRU_MODEL_DIR) -> "ExportedGRUEventTypeModel":
        directory = Path(model_dir).resolve()
        config_path = directory / "model_config_gru.json"
        vocabulary_path = directory / "gru_event_vocabulary.json"
        source_path = directory / "model_source_gru.py"
        checkpoint_path = directory / "best_gru_model.pth"
        if not all(path.is_file() for path in (config_path, vocabulary_path, source_path, checkpoint_path)):
            raise GRUModelPackageError("the GRU model package is incomplete")

        config = _read_json(config_path)
        vocabulary = _read_json(vocabulary_path)
        if not isinstance(vocabulary, list) or not vocabulary:
            raise GRUModelPackageError("GRU vocabulary must be a non-empty list")
        if any(type(token) is not str for token in vocabulary):
            raise GRUModelPackageError("GRU vocabulary tokens must be strings")
        required_config = ("embedding_dim", "hidden_dim", "seq_len", "num_layers")
        if any(type(config.get(key)) is not int or config[key] < 1 for key in required_config):
            raise GRUModelPackageError("GRU config has invalid dimensions")

        spec = importlib.util.spec_from_file_location(
            "_cyberattack_gru_event_type_model", source_path
        )
        if spec is None or spec.loader is None:
            raise GRUModelPackageError("cannot import GRU model architecture")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        model_class = getattr(module, "GRUEventTypeModel", None)
        if not isinstance(model_class, type) or not issubclass(model_class, nn.Module):
            raise GRUModelPackageError("model_source_gru.py defines no GRUEventTypeModel")

        model = model_class(
            vocab_size=len(vocabulary),
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise GRUModelPackageError("checkpoint must contain model_state_dict")
        state_dict = checkpoint["model_state_dict"]
        if not isinstance(state_dict, dict) or not all(
            isinstance(key, str) and isinstance(value, Tensor)
            for key, value in state_dict.items()
        ):
            raise GRUModelPackageError("checkpoint model_state_dict is invalid")
        model.load_state_dict(state_dict, strict=True)
        model.cpu().eval()

        checkpoint_vocab = checkpoint.get("vocab")
        if checkpoint_vocab != vocabulary:
            raise GRUModelPackageError("checkpoint vocabulary does not match the package vocabulary")
        if checkpoint.get("embedding_dim") != config["embedding_dim"]:
            raise GRUModelPackageError("checkpoint embedding dimension does not match config")
        if checkpoint.get("hidden_dim") != config["hidden_dim"]:
            raise GRUModelPackageError("checkpoint hidden dimension does not match config")
        if checkpoint.get("seq_len") != config["seq_len"]:
            raise GRUModelPackageError("checkpoint sequence length does not match config")

        return cls(
            model=model,
            model_dir=directory,
            config=config,
            vocabulary=vocabulary,
        )

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "model_dir": str(self.model_dir),
            "version": str(self.config.get("version", "GRU-CADETS-V2")),
            "architecture": "GRUEventTypeModel",
            "device": "cpu",
            "sequence_length": self.config["seq_len"],
            "training_data_note": "trained CADETS checkpoint; independent-held-out evaluation is required",
            "role": "event-type reranker only",
        }

    @torch.inference_mode()
    def extract_features(
        self,
        token_windows: Sequence[Sequence[int]],
        *,
        batch_size: int = 512,
        include_hidden: bool = True,
        include_logits: bool = True,
        include_probabilities: bool = True,
    ) -> dict[str, object]:
        """Extract sequence-level GRU features for a separate XGBoost model."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not token_windows:
            return {
                "logits": [],
                "probabilities": [],
                "hidden": [],
                "max_confidence": [],
                "normalized_entropy": [],
            }

        seq_len = int(self.config["seq_len"])
        logits_batches = []
        probability_batches = []
        hidden_batches = []
        confidence_batches = []
        entropy_batches = []

        for start in range(0, len(token_windows), batch_size):
            batch = []
            for window in token_windows[start:start + batch_size]:
                tokens = list(window)
                if len(tokens) > seq_len:
                    tokens = tokens[-seq_len:]
                if len(tokens) < seq_len:
                    tokens = [self.pad_index] * (seq_len - len(tokens)) + tokens
                batch.append(tokens)

            input_ids = torch.tensor(batch, dtype=torch.long, device="cpu")
            output = self.model(input_ids, return_hidden=True)
            logits, hidden = output
            probabilities = torch.softmax(logits, dim=-1)
            max_confidence = probabilities.max(dim=-1).values
            entropy = (
                -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
                / np.log(max(probabilities.shape[-1], 2))
            )

            logits_batches.append(logits.cpu())
            probability_batches.append(probabilities.cpu())
            hidden_batches.append(hidden.cpu())
            confidence_batches.append(max_confidence.cpu())
            entropy_batches.append(entropy.cpu())

        logits = torch.cat(logits_batches, dim=0)
        probabilities = torch.cat(probability_batches, dim=0)
        hidden = torch.cat(hidden_batches, dim=0)
        max_confidence = torch.cat(confidence_batches, dim=0)
        normalized_entropy = torch.cat(entropy_batches, dim=0)

        return {
            "logits": logits.numpy() if include_logits else None,
            "probabilities": probabilities.numpy() if include_probabilities else None,
            "hidden": hidden.numpy() if include_hidden else None,
            "max_confidence": max_confidence.numpy(),
            "normalized_entropy": normalized_entropy.numpy(),
        }

    def predict(
        self,
        recent_event_types: Sequence[str],
    ) -> GRUTypePrediction:
        seq_len = int(self.config["seq_len"])
        context = list(recent_event_types[-(seq_len - 1):])
        tokens = [self.pad_index] * max(0, seq_len - 1 - len(context))
        for event_type in context:
            raw_type = _raw_event_type(event_type)
            tokens.append(self.token_to_index.get(raw_type, self.unknown_index))
        tokens.append(self.mask_index)
        input_ids = torch.tensor([tokens], dtype=torch.long)

        with torch.no_grad():
            probabilities = torch.softmax(self.model(input_ids), dim=-1)[0]

        combined: dict[str, float] = {}
        for index, probability in enumerate(probabilities.tolist()):
            raw_type = self.vocabulary[index]
            if raw_type in {"<PAD>", "<MASK>", "<UNK>"}:
                continue
            normalized = _normalized_event_type(raw_type)
            combined[normalized] = combined.get(normalized, 0.0) + float(probability)

        top_event_type = max(combined, key=combined.get)
        return GRUTypePrediction(
            event_type_probabilities=combined,
            top_event_type=top_event_type,
            top_probability=float(combined[top_event_type]),
        )
