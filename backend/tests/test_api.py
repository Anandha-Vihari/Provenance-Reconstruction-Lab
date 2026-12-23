import unittest
from unittest.mock import patch

from backend.api import _execute_direct_reconstruction, _execute_reconstruction
from reconstruction.data.normalization import ProvenanceEvent


def _events(count):
    return [
        ProvenanceEvent(
            event_id=f"event-{index}",
            timestamp=float(index),
            source_id="process-1",
            source_type="process",
            event_type="WRITE" if index % 2 == 0 else "READ",
            destination_id=f"file-{index % 3}",
            destination_type="file",
            raw_event={"index": index},
        )
        for index in range(count)
    ]


class ReconstructionWorkflowTests(unittest.TestCase):
    def test_direct_mode_uses_all_events_without_splitting_or_deletion(self):
        uploaded = _events(12)
        with (
            patch("backend.api.split_events", side_effect=AssertionError("split called")),
            patch(
                "backend.api.make_corrupted_sample",
                side_effect=AssertionError("deletion called"),
            ),
        ):
            result = _execute_direct_reconstruction(
                uploaded,
                algorithm="markov",
                gap_threshold=0.5,
                confidence_threshold=0.3,
            )

        self.assertEqual(result["mode"], "direct")
        self.assertFalse(result["ground_truth_available"])
        self.assertEqual(len(result["corrupted_sequence"]), len(uploaded))
        self.assertEqual(
            [event["event_id"] for event in result["corrupted_sequence"]],
            [event.event_id for event in uploaded],
        )
        self.assertTrue(
            {
                event.event_id for event in uploaded
            }.issubset(
                {event["event_id"] for event in result["reconstructed_sequence"]}
            )
        )
        self.assertEqual(result["actual_withheld_events"], [])
        self.assertIsNone(result["metrics"])
        self.assertNotIn("split_counts", result)

    def test_evaluation_mode_keeps_split_and_metric_workflow(self):
        result = _execute_reconstruction(
            _events(40),
            algorithm="markov",
            strategy="none",
            missing_ratio=0.0,
            seed=7,
            gap_threshold=0.5,
            confidence_threshold=0.3,
        )

        counts = result["split_counts"]
        self.assertEqual(result["mode"], "evaluation")
        self.assertEqual(sum(counts.values()), 40)
        self.assertEqual(len(result["corrupted_sequence"]), counts["test"])
        self.assertEqual(result["actual_withheld_events"], [])
        self.assertIsInstance(result["metrics"], dict)
        self.assertEqual(result["predicted_missing_events"], [])


if __name__ == "__main__":
    unittest.main()
