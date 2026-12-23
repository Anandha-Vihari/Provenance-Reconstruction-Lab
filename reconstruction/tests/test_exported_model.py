import unittest
import numpy as np
import pandas as pd
from pathlib import Path

from reconstruction.data.normalization import ProvenanceEvent
from reconstruction.graph.temporal_graph import TemporalProvenanceGraph
from reconstruction.inference.exported_model import (
    ExportedHybridModel,
    ModelPackageError,
    reconstruct_with_exported_model,
)
from reconstruction.inference.gru_model import ExportedGRUEventTypeModel
from reconstruction.inference.gru_xgboost import (
    build_gru_xgboost_features,
    train_hybrid_xgboost,
)


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "v4"
GRU_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "gru"


class ExportedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ExportedHybridModel.load(MODEL_DIR)

    def setUp(self):
        self.events = [
            ProvenanceEvent("e1", 1.0, "p1", "process", "WRITE", "f1", "file"),
            ProvenanceEvent("e2", 2.0, "p1", "process", "READ", "f1", "file"),
            ProvenanceEvent("e3", 3.0, "p1", "process", "CLOSE", "f1", "file"),
        ]

    def test_checkpoint_loads_strictly_on_cpu_and_predicts_expected_shapes(self):
        self.assertEqual(self.model.package_version, "V4")
        self.assertEqual(next(self.model.model.parameters()).device.type, "cpu")
        self.assertFalse(self.model.model.training)

        graph = TemporalProvenanceGraph.from_events(self.events)
        prediction = self.model.predict(self.events, graph)

        self.assertGreaterEqual(prediction.gap_detector_score, 0.0)
        self.assertLessEqual(prediction.gap_detector_score, 1.0)
        self.assertEqual(prediction.predicted_count, len(prediction.slots))
        self.assertLessEqual(prediction.predicted_count, self.model.config["max_missing"])

    def test_inactive_slots_expose_type_distributions_without_changing_count_gate(self):
        graph = TemporalProvenanceGraph.from_events(self.events)
        gated = self.model.predict(
            self.events,
            graph,
            gap_threshold=1.0,
            include_inactive_slots=True,
        )
        ordinary = self.model.predict(
            self.events,
            graph,
            gap_threshold=1.0,
        )

        self.assertEqual(gated.predicted_count, 0)
        self.assertEqual(ordinary.predicted_count, 0)
        self.assertEqual(len(gated.slots), self.model.config["max_missing"])
        self.assertEqual(ordinary.slots, ())
        self.assertTrue(gated.slots[0].event_type_probabilities)
        self.assertTrue(gated.slots[0].source_type_probabilities)
        self.assertTrue(gated.slots[0].destination_type_probabilities)
        self.assertGreater(
            sum(gated.slots[0].event_type_probabilities.values()), 0.0
        )

    def test_loader_rejects_non_v4_model_packages(self):
        with self.assertRaises(ModelPackageError):
            ExportedHybridModel.load(MODEL_DIR.parent / "not-a-v4-package")

    def test_neural_adapter_preserves_observations_and_unknown_entity_ids(self):
        graph = TemporalProvenanceGraph.from_events(self.events)
        result = reconstruct_with_exported_model(
            self.events, model=self.model, graph=graph
        )

        self.assertEqual(result.algorithm, "neural")
        self.assertEqual(result.observed_events, tuple(self.events))
        self.assertEqual(
            [item for item in result.reconstructed_events if item in self.events],
            self.events,
        )
        self.assertTrue(
            all(
                item.source_id == "UNKNOWN" and item.destination_id == "UNKNOWN"
                for item in result.inferred_events
            )
        )
        self.assertTrue(
            all(
                self.events[0].timestamp
                <= item.estimated_timestamp
                <= self.events[-1].timestamp
                for item in result.inferred_events
            )
        )


class GRUEventTypeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ExportedGRUEventTypeModel.load(GRU_MODEL_DIR)

    def test_checkpoint_loads_strictly_on_cpu_and_returns_type_distribution(self):
        prediction = self.model.predict(["READ", "WRITE", "OPEN", "READ", "CLOSE"])
        self.assertEqual(next(self.model.model.parameters()).device.type, "cpu")
        self.assertFalse(self.model.model.training)
        self.assertEqual(self.model.config["seq_len"], 6)
        self.assertEqual(self.model.metadata["version"], "GRU-CADETS-V2")
        self.assertIn(prediction.top_event_type, prediction.event_type_probabilities)
        self.assertGreater(sum(prediction.event_type_probabilities.values()), 0.99)
        self.assertLess(sum(prediction.event_type_probabilities.values()), 1.01)
        self.assertGreater(prediction.top_probability, 0.0)

    def test_gru_features_can_be_combined_with_manual_tabular_features(self):
        windows = [
            [1, 5, 18, 24, 2, 0],
            [3, 4, 7, 14, 9, 11],
        ]
        manual = pd.DataFrame({
            "event_count": [10, 8],
            "sensitive_path_flag": [1, 0],
        })
        combined = build_gru_xgboost_features(
            self.model,
            windows,
            manual,
        )
        self.assertEqual(len(combined), 2)
        self.assertIn("gru_max_confidence", combined.columns)
        self.assertIn("gru_normalized_entropy", combined.columns)
        self.assertIn("event_count", combined.columns)
        self.assertIn("sensitive_path_flag", combined.columns)
        self.assertTrue(
            np.isfinite(combined.to_numpy(dtype=float)).all()
        )

    def test_hybrid_xgboost_trains_on_manual_and_gru_features(self):
        windows = [
            [1, 5, 18, 24, 2, 0],
            [3, 4, 7, 14, 9, 11],
            [1, 5, 18, 24, 2, 8],
            [3, 4, 7, 14, 9, 11],
        ]
        manual = pd.DataFrame({
            "event_count": [10, 8, 12, 7],
            "sensitive_path_flag": [1, 0, 1, 0],
        })
        labels = [1, 0, 1, 0]
        try:
            result = train_hybrid_xgboost(
                gru_model=self.model,
                token_windows=windows,
                manual_features=manual,
                labels=labels,
                train_indices=[0, 1],
                test_indices=[2, 3],
                xgb_params={"n_estimators": 10, "max_depth": 2},
            )
        except ImportError:
            self.skipTest("xgboost or scikit-learn is not installed")
        self.assertEqual(len(result.predictions), 2)
        self.assertEqual(result.test_features.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
