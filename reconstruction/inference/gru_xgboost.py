from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from reconstruction.inference.gru_model import ExportedGRUEventTypeModel


@dataclass(frozen=True)
class HybridTrainingResult:
    model: object
    train_features: pd.DataFrame
    test_features: pd.DataFrame
    train_labels: np.ndarray
    test_labels: np.ndarray
    predictions: np.ndarray
    probabilities: np.ndarray


def build_gru_xgboost_features(
    gru_model: ExportedGRUEventTypeModel,
    token_windows: Sequence[Sequence[int]],
    manual_features: pd.DataFrame,
) -> pd.DataFrame:
    """Combine ordered manual features with GRU logits and sequence embeddings."""
    if len(token_windows) != len(manual_features):
        raise ValueError(
            "token_windows and manual_features must have the same number of rows"
        )

    extracted = gru_model.extract_features(token_windows)
    feature_parts = [manual_features.reset_index(drop=True).copy()]

    logits = extracted["logits"]
    probabilities = extracted["probabilities"]
    hidden = extracted["hidden"]
    if logits is not None:
        feature_parts.append(
            pd.DataFrame(
                logits,
                columns=[
                    f"gru_logit_{index}"
                    for index in range(logits.shape[1])
                ],
            )
        )
    if probabilities is not None:
        feature_parts.append(
            pd.DataFrame(
                probabilities,
                columns=[
                    f"gru_probability_{index}"
                    for index in range(probabilities.shape[1])
                ],
            )
        )
    if hidden is not None:
        feature_parts.append(
            pd.DataFrame(
                hidden,
                columns=[
                    f"gru_hidden_{index}"
                    for index in range(hidden.shape[1])
                ],
            )
        )

    feature_parts.extend([
        pd.DataFrame(
            extracted["max_confidence"],
            columns=["gru_max_confidence"],
        ),
        pd.DataFrame(
            extracted["normalized_entropy"],
            columns=["gru_normalized_entropy"],
        ),
    ])
    return pd.concat(feature_parts, axis=1)


def train_hybrid_xgboost(
    *,
    gru_model: ExportedGRUEventTypeModel,
    token_windows: Sequence[Sequence[int]],
    manual_features: pd.DataFrame,
    labels: Sequence[int],
    train_indices: Sequence[int] | None = None,
    test_indices: Sequence[int] | None = None,
    random_state: int = 42,
    xgb_params: Mapping[str, object] | None = None,
) -> HybridTrainingResult:
    """Train XGBoost on manual features plus frozen-GRU sequence features."""
    try:
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier
    except ImportError as error:
        raise ImportError(
            "Hybrid XGBoost training requires scikit-learn and xgboost"
        ) from error

    labels_array = np.asarray(labels)
    row_count = len(labels_array)
    if len(token_windows) != row_count or len(manual_features) != row_count:
        raise ValueError("windows, manual features, and labels require equal lengths")

    all_indices = np.arange(row_count)
    if train_indices is None or test_indices is None:
        if train_indices is not None or test_indices is not None:
            raise ValueError("provide both train_indices and test_indices or neither")
        train_indices, test_indices = train_test_split(
            all_indices,
            test_size=0.2,
            random_state=random_state,
            stratify=labels_array if len(np.unique(labels_array)) > 1 else None,
        )

    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    if set(train_indices).intersection(test_indices):
        raise ValueError("train_indices and test_indices must be disjoint")

    train_windows = [token_windows[index] for index in train_indices]
    test_windows = [token_windows[index] for index in test_indices]
    train_manual = manual_features.iloc[train_indices].reset_index(drop=True)
    test_manual = manual_features.iloc[test_indices].reset_index(drop=True)

    train_features = build_gru_xgboost_features(
        gru_model,
        train_windows,
        train_manual,
    )
    test_features = build_gru_xgboost_features(
        gru_model,
        test_windows,
        test_manual,
    )

    train_labels = labels_array[train_indices]
    test_labels = labels_array[test_indices]
    num_classes = len(np.unique(labels_array))

    params: dict[str, object] = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": random_state,
        "n_jobs": 4,
        "tree_method": "hist",
        "device": "cpu",
        "eval_metric": "auc" if num_classes == 2 else "mlogloss",
        "objective": "binary:logistic" if num_classes == 2 else "multi:softprob",
    }
    if xgb_params:
        params.update(dict(xgb_params))
    if num_classes == 2:
        params.setdefault(
            "scale_pos_weight",
            max(np.sum(train_labels == 0) / max(np.sum(train_labels == 1), 1), 1.0),
        )

    model = XGBClassifier(**params)
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    probabilities = model.predict_proba(test_features)

    return HybridTrainingResult(
        model=model,
        train_features=train_features,
        test_features=test_features,
        train_labels=train_labels,
        test_labels=test_labels,
        predictions=predictions,
        probabilities=probabilities,
    )
