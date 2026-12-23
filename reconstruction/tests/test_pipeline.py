import unittest
import json
import tempfile
from pathlib import Path

from reconstruction.algorithms.markov import MarkovReconstructor
from reconstruction.algorithms.sequence_alignment import (
    needleman_wunsch,
    retrieve_historical_candidates,
)
from reconstruction.evaluation.metrics import evaluate_reconstruction
from reconstruction.data.corruption import make_corrupted_sample
from reconstruction.data.normalization import (
    CADETS_EVENT_MAP,
    CADETS_REVERSED_EVENT_TYPES,
    NormalizationError,
    ProvenanceEvent,
    iter_normalized_file,
    normalize_record,
)
from reconstruction.data.splitting import split_events
from reconstruction.graph.temporal_graph import (
    TemporalGraphScorer,
    TemporalProvenanceGraph,
    event_types_compatible,
)
from reconstruction.inference.reconstruction import (
    ReconstructionCandidate,
    _filter_combined_candidates,
    reconstruct,
)


def event(event_id, timestamp, event_type, trace_id="trace"):
    return {
        "event_id": event_id,
        "timestamp": timestamp,
        "source_id": "proc",
        "source_type": "process",
        "event_type": event_type,
        "destination_id": "file",
        "destination_type": "file",
        "trace_id": trace_id,
        "status": "observed",
    }


class NormalizationTests(unittest.TestCase):
    def test_normalizes_cadets_envelope_and_nanosecond_timestamp(self):
        record = {
            "datum": {
                "com.bbn.tc.schema.avro.cdm18.Event": {
                    "uuid": "e1",
                    "timestampNanos": 1_700_000_000_000_000_000,
                    "type": "EVENT_WRITE",
                    "subject": {"com.bbn.tc.schema.avro.cdm18.UUID": "p1"},
                    "predicateObject": {
                        "com.bbn.tc.schema.avro.cdm18.UUID": "f1"
                    },
                }
            }
        }
        normalized = normalize_record(
            record, event_mappings=CADETS_EVENT_MAP, timestamp_unit="auto"
        )
        self.assertEqual(normalized.event_id, "e1")
        self.assertEqual(normalized.timestamp, 1_700_000_000.0)
        self.assertEqual(normalized.source_id, "p1")
        self.assertEqual(normalized.destination_id, "f1")
        self.assertEqual(normalized.event_type, "WRITE")
        self.assertEqual(normalized.raw_event, record)

    def test_reverses_cadets_receive_edges_without_mutating_raw_record(self):
        record = {
            "datum": {
                "com.bbn.tc.schema.avro.cdm18.Event": {
                    "uuid": "e1",
                    "timestampNanos": 1_700_000_000_000_000_000,
                    "type": "EVENT_RECVFROM",
                    "subject": {"com.bbn.tc.schema.avro.cdm18.UUID": "p1"},
                    "predicateObject": {
                        "com.bbn.tc.schema.avro.cdm18.UUID": "n1"
                    },
                }
            }
        }
        normalized = normalize_record(
            record,
            event_mappings=CADETS_EVENT_MAP,
            entity_types={"p1": "process", "n1": "network"},
            reverse_event_types=CADETS_REVERSED_EVENT_TYPES,
        )
        self.assertEqual((normalized.source_id, normalized.destination_id), ("n1", "p1"))
        self.assertEqual((normalized.source_type, normalized.destination_type), ("network", "process"))
        self.assertEqual(normalized.event_type, "RECEIVE")
        self.assertEqual(record["datum"]["com.bbn.tc.schema.avro.cdm18.Event"]["subject"]["com.bbn.tc.schema.avro.cdm18.UUID"], "p1")

    def test_rejects_missing_required_fields(self):
        with self.assertRaisesRegex(NormalizationError, "record 4"):
            normalize_record({"timestamp": 1}, index=4)

    def test_streams_cadets_line_json_even_with_json_extension(self):
        records = [
            {
                "timestamp": timestamp,
                "src_id": f"p{index}",
                "edge_type": "READ",
                "dst_id": f"f{index}",
            }
            for index, timestamp in enumerate((1, 2))
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cadets.json"
            path.write_text(
                "\n".join(json.dumps(record) for record in records),
                encoding="utf-8",
            )
            normalized = list(iter_normalized_file(path))
        self.assertEqual([item.event_id for item in normalized], ["event_0", "event_1"])
        self.assertEqual([item.timestamp for item in normalized], [1.0, 2.0])


class CorruptionTests(unittest.TestCase):
    def setUp(self):
        self.events = [event(str(i), i, "READ" if i % 2 else "WRITE") for i in range(10)]

    def test_seeded_deletion_is_repeatable_and_keeps_targets_separate(self):
        first = make_corrupted_sample(self.events, missing_ratio=0.3, seed=17)
        second = make_corrupted_sample(self.events, missing_ratio=0.3, seed=17)
        self.assertEqual(first.withheld_positions, second.withheld_positions)
        self.assertEqual(len(first.withheld_events), 3)
        self.assertEqual(
            {item["event_id"] for item in first.observed_events}.isdisjoint(
                item["event_id"] for item in first.withheld_events
            ),
            True,
        )

    def test_continuous_and_filtered_deletion_obey_constraints(self):
        continuous = make_corrupted_sample(
            self.events, strategy="continuous", missing_ratio=0.4, seed=2
        )
        self.assertEqual(
            list(continuous.withheld_positions),
            list(range(continuous.withheld_positions[0], continuous.withheld_positions[-1] + 1)),
        )
        selected = make_corrupted_sample(
            self.events,
            strategy="event_type",
            event_types={"READ"},
            missing_ratio=0.5,
            seed=2,
        )
        self.assertTrue(all(item["event_type"] == "READ" for item in selected.withheld_events))
        unchanged = make_corrupted_sample(self.events, strategy="none")
        self.assertEqual(len(unchanged.observed_events), len(self.events))
        self.assertFalse(unchanged.withheld_events)


class SplittingTests(unittest.TestCase):
    def test_trace_split_never_splits_a_trace(self):
        events = [
            event(f"{trace}-{i}", i, "READ", trace)
            for trace in ("a", "b", "c", "d", "e", "f")
            for i in range(2)
        ]
        split = split_events(events, seed=5)
        trace_sets = [
            {item["trace_id"] for item in split[name]}
            for name in ("train", "validation", "test")
        ]
        self.assertFalse(trace_sets[0] & trace_sets[1])
        self.assertFalse(trace_sets[0] & trace_sets[2])
        self.assertFalse(trace_sets[1] & trace_sets[2])

    def test_missing_trace_ids_use_chronological_partitions(self):
        events = [event(str(i), i, "READ", None) for i in range(8)]
        split = split_events(events)
        self.assertLess(split["train"][-1]["timestamp"], split["validation"][0]["timestamp"])
        self.assertLess(
            split["validation"][-1]["timestamp"], split["test"][0]["timestamp"]
        )


class BaselineTests(unittest.TestCase):
    def test_markov_scores_no_event_and_missing_candidates(self):
        model = MarkovReconstructor(alpha=0.1).fit(
            [["WRITE", "EXECUTE", "READ", "CONNECT"]] * 4
        )
        candidates = model.score_gap("EXECUTE", "CONNECT")
        self.assertEqual(candidates[0].event_type, "READ")
        self.assertIn(None, [candidate.event_type for candidate in candidates])

    def test_alignment_extracts_deleted_event_from_training_history(self):
        reference = ["WRITE", "EXECUTE", "READ", "CONNECT"]
        query = ["WRITE", "EXECUTE", "CONNECT"]
        aligned = needleman_wunsch(reference, query)
        missing = [
            left
            for left, right in zip(aligned.reference, aligned.query)
            if left is not None and right is None
        ]
        self.assertEqual(missing, ["READ"])
        matches = retrieve_historical_candidates(
            query, [reference, ["OPEN", "CLOSE"]], top_k=1
        )
        self.assertEqual(matches[0].missing_events, ("READ",))


class GraphAndReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            ProvenanceEvent("e1", 1.0, "p1", "process", "WRITE", "f1", "file"),
            ProvenanceEvent("e2", 2.0, "p1", "process", "READ", "f2", "file"),
            ProvenanceEvent("e3", 3.0, "p1", "process", "CONNECT", "n1", "network"),
            ProvenanceEvent("e4", 4.0, "p2", "process", "FORK", "p1", "process"),
        ]

    def test_temporal_multigraph_retains_parallel_timestamped_edges(self):
        graph = TemporalProvenanceGraph.from_events(
            [self.events[0], ProvenanceEvent("e1b", 1.5, "p1", "process", "WRITE", "f1", "file")]
        )
        self.assertEqual(graph.node_count, 2)
        self.assertEqual(graph.edge_count, 2)
        self.assertEqual(graph.graph.number_of_edges("p1", "f1"), 2)
        features = graph.structural_features("p1", timestamp=1.0, window_seconds=0.1)
        self.assertEqual(features["out_degree"], 1)
        self.assertEqual(
            graph.temporal_neighborhood("p1", timestamp=1.0, window_seconds=0.2).number_of_edges(),
            1,
        )

    def test_typed_directed_link_scores_and_process_ancestry(self):
        graph = TemporalProvenanceGraph.from_events(
            [
                ProvenanceEvent("a", 1.0, "p1", "process", "READ", "f1", "file"),
                ProvenanceEvent("b", 2.0, "f1", "file", "FLOWS_TO", "p2", "process"),
                ProvenanceEvent("c", 3.0, "p2", "process", "FORK", "p3", "process"),
            ]
        )
        scorer = TemporalGraphScorer(graph)
        scores = scorer.score("FORK", "p1", "p2", timestamp=1.5, interval=(1.0, 2.0))
        self.assertGreater(scores["common_neighbors"], 0)
        self.assertEqual(scores["entity_compatibility"], 1.0)
        self.assertFalse(event_types_compatible("READ", "file", "process"))
        self.assertEqual(graph.process_ancestors("p3"), ["p2"])

    def test_reconstruction_keeps_observed_events_and_returns_scored_candidates(self):
        training = [self.events[:3], self.events[:3]]
        model = MarkovReconstructor(alpha=0.1).fit(training)
        observed = [self.events[0], self.events[2]]
        graph = TemporalProvenanceGraph.from_events(
            [event for sequence in training for event in sequence] + observed
        )
        result = reconstruct(
            observed,
            markov=model,
            training_sequences=training,
            graph=graph,
            algorithm="hybrid",
            max_missing_events=1,
        )
        self.assertEqual(result.observed_events, tuple(observed))
        self.assertEqual(result.reconstructed_events[0], observed[0])
        self.assertEqual(result.reconstructed_events[-1], observed[-1])
        self.assertTrue(result.gaps[0].candidates)
        self.assertTrue(any(item.event_type is None for item in result.gaps[0].candidates))
        self.assertTrue(
            all(
                item.status == "inferred"
                and "probability" not in item.supporting_evidence
                for item in result.inferred_events
            )
        )

    def test_reconstruction_preserves_boundary_source_and_destination_ids(self):
        first = ProvenanceEvent("e1", 1.0, "p1", "process", "WRITE", "f1", "file")
        last = ProvenanceEvent("e2", 3.0, "p1", "process", "READ", "f1", "file")
        histories = [[first, last] for _ in range(4)]
        markov = MarkovReconstructor(alpha=0.1).fit(histories)
        graph = TemporalProvenanceGraph.from_events(histories[0])

        result = reconstruct(
            [first, last],
            markov=markov,
            training_sequences=histories,
            graph=graph,
            algorithm="hybrid",
            max_missing_events=1,
            insertion_threshold=0.0,
        )

        if result.inferred_events:
            inferred = result.inferred_events[0]
            self.assertEqual(inferred.source_id, "p1")
            self.assertEqual(inferred.destination_id, "f1")

    def test_reconstruction_inserts_supported_single_missing_event(self):
        write = ProvenanceEvent("w", 1.0, "p1", "process", "WRITE", "f1", "file")
        read = ProvenanceEvent("r", 2.0, "p1", "process", "READ", "f1", "file")
        connect = ProvenanceEvent("c", 3.0, "p1", "process", "CONNECT", "n1", "network")
        histories = [[write, read, connect] for _ in range(4)]
        model = MarkovReconstructor(alpha=0.1).fit(histories)
        result = reconstruct(
            [write, connect],
            markov=model,
            training_sequences=histories,
            algorithm="hybrid",
            max_missing_events=2,
        )
        self.assertEqual([item.event_type for item in result.inferred_events], ["READ"])
        inferred = result.inferred_events[0]
        self.assertGreater(write.timestamp, 0)
        self.assertGreater(inferred.estimated_timestamp, write.timestamp)
        self.assertLess(inferred.estimated_timestamp, connect.timestamp)
        self.assertTrue(inferred.event_id.startswith("inferred:"))

    def test_combined_reranks_candidates_and_applies_confidence_filter(self):
        write = ProvenanceEvent("w", 1.0, "p1", "process", "WRITE", "f1", "file")
        read = ProvenanceEvent("r", 2.0, "p1", "process", "READ", "f1", "file")
        connect = ProvenanceEvent("c", 3.0, "p1", "process", "CONNECT", "n1", "network")
        histories = [[write, read, connect] for _ in range(4)]
        model = MarkovReconstructor(alpha=0.1).fit(histories)
        observed = [write, connect]
        graph = TemporalProvenanceGraph.from_events(
            [item for sequence in histories for item in sequence] + observed
        )
        neural_type_scores = {
            "event": {"READ": 0.99, "WRITE": 0.001, "CONNECT": 0.001},
            "source": {"process": 0.99},
            "destination": {"file": 0.99, "network": 0.01},
        }

        result = reconstruct(
            observed,
            markov=model,
            training_sequences=histories,
            graph=graph,
            algorithm="combined",
            max_missing_events=1,
            insertion_threshold=0.1,
            neural_type_scores=neural_type_scores,
            neural_gap_score=0.8,
        )

        read_candidate = next(
            candidate
            for candidate in result.gaps[0].candidates
            if candidate.event_type == "READ"
        )
        self.assertIn("v4_type_score", read_candidate.component_scores)
        self.assertIn(
            "V4 sequence-level event/entity type scores reranked this candidate",
            read_candidate.supporting_evidence,
        )
        self.assertEqual(result.algorithm, "combined")
        self.assertEqual(result.observed_events, tuple(observed))
        self.assertTrue(any(event.event_type == "READ" for event in result.inferred_events))
        self.assertEqual(
            len(
                {
                    (event.event_type, event.source_id, event.destination_id)
                    for event in result.inferred_events
                }
            ),
            len(result.inferred_events),
        )

        filtered = reconstruct(
            observed,
            markov=model,
            training_sequences=histories,
            graph=graph,
            algorithm="combined",
            max_missing_events=1,
            insertion_threshold=1.0,
            neural_type_scores=neural_type_scores,
            neural_gap_score=0.8,
        )
        self.assertFalse(filtered.inferred_events)
        self.assertEqual(filtered.reconstructed_events[0], observed[0])
        self.assertEqual(filtered.reconstructed_events[-1], observed[-1])

    def test_combined_filter_deduplicates_and_rejects_invalid_candidates(self):
        def candidate(event_id, event_type, source_type, destination_type, timestamp):
            return ReconstructionCandidate(
                event_id=event_id,
                event_type=event_type,
                source_id="source",
                source_type=source_type,
                destination_id="destination",
                destination_type=destination_type,
                estimated_timestamp=timestamp,
                score=0.8,
                component_scores={},
                supporting_evidence=(),
                status="inferred",
            )

        valid = candidate("valid", "READ", "process", "file", 1.5)
        selected = _filter_combined_candidates(
            [
                valid,
                candidate("duplicate", "READ", "process", "file", 1.6),
                candidate("invalid", "READ", "file", "process", 1.7),
                candidate("outside", "READ", "process", "file", 2.1),
            ],
            interval_start=1.0,
            interval_end=2.0,
        )
        self.assertEqual(selected, [valid])

    def test_metrics_score_type_and_endpoints_separately_from_detection(self):
        truth = [
            ProvenanceEvent("e1", 1.0, "p1", "process", "READ", "f1", "file"),
            ProvenanceEvent("e2", 2.0, "p1", "process", "WRITE", "f1", "file"),
            ProvenanceEvent("e3", 3.0, "p1", "process", "CONNECT", "n1", "network"),
        ]
        inferred = type(
            "Inferred",
            (),
            {
                "event_type": "WRITE",
                "source_id": "UNKNOWN",
                "destination_id": "f1",
                "estimated_timestamp": 2.0,
                "status": "inferred",
            },
        )()
        metrics = evaluate_reconstruction(
            truth, [truth[0], truth[2]], [truth[0], inferred, truth[2]]
        )
        self.assertEqual(metrics["missing_event_precision"], 1.0)
        self.assertEqual(metrics["missing_event_recall"], 1.0)
        self.assertEqual(metrics["event_type_accuracy"], 1.0)
        self.assertEqual(metrics["source_recovery_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
