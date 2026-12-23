"""Directed temporal multigraph helpers for provenance reconstruction."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable, Optional

import networkx as nx

_COMPATIBLE_TYPES = {
    "ACCEPT": ({"process"}, {"network", "socket", "netflow"}),
    "CLOSE": ({"process"}, {"file", "network", "socket", "netflow"}),
    "CONNECT": ({"process"}, {"network", "socket", "netflow"}),
    "CREATE": ({"process"}, {"file", "process"}),
    "DELETE": ({"process"}, {"file"}),
    "EXECUTE": ({"process", "file"}, {"process", "file"}),
    "FORK": ({"process"}, {"process"}),
    "OPEN": ({"process"}, {"file"}),
    "READ": ({"process"}, {"file", "network", "socket", "netflow"}),
    "RECEIVE": ({"process", "network", "socket", "netflow"}, {"process", "network", "socket", "netflow"}),
    "SEND": ({"process", "network", "socket", "netflow"}, {"process", "network", "socket", "netflow"}),
    "WRITE": ({"process"}, {"file", "network", "socket", "netflow"}),
}

_TYPE_ALIASES = {
    "subject": "process",
    "fileobject": "file",
    "file": "file",
    "netflow": "network",
    "network": "network",
    "socket": "network",
    "process": "process",
}


def canonical_entity_type(entity_type: str) -> str:
    """Map dataset-specific labels to process/file/network/unknown."""
    lowered = entity_type.strip().lower()
    return _TYPE_ALIASES.get(lowered, lowered if lowered in {"user"} else "unknown")


def event_types_compatible(
    event_type: str, source_type: str, destination_type: str
) -> bool:
    """Check known operation/entity constraints; unknown types remain permissible."""
    allowed = _COMPATIBLE_TYPES.get(event_type.upper())
    if allowed is None:
        return True
    source = canonical_entity_type(source_type)
    destination = canonical_entity_type(destination_type)
    return (
        source == "unknown"
        or destination == "unknown"
        or (source in allowed[0] and destination in allowed[1])
    )


def _event_value(event: Any, name: str) -> Any:
    if isinstance(event, dict):
        return event.get(name)
    return getattr(event, name, None)


class TemporalProvenanceGraph:
    """NetworkX MultiDiGraph whose edges retain individual timestamped events."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    @classmethod
    def from_events(cls, events: Iterable[Any]) -> "TemporalProvenanceGraph":
        instance = cls()
        for event in events:
            instance.add_event(event)
        return instance

    def add_event(self, event: Any) -> None:
        source = str(_event_value(event, "source_id"))
        destination = str(_event_value(event, "destination_id"))
        source_type = str(_event_value(event, "source_type") or "unknown")
        destination_type = str(_event_value(event, "destination_type") or "unknown")
        event_id = str(_event_value(event, "event_id") or f"edge_{self.graph.number_of_edges()}")
        attributes = {
            "event_id": event_id,
            "timestamp": float(_event_value(event, "timestamp")),
            "event_type": str(_event_value(event, "event_type")).upper(),
            "status": str(_event_value(event, "status") or "observed"),
            "event": event,
        }
        self.graph.add_node(
            source,
            entity_type=source_type,
            entity_type_normalized=canonical_entity_type(source_type),
        )
        self.graph.add_node(
            destination,
            entity_type=destination_type,
            entity_type_normalized=canonical_entity_type(destination_type),
        )
        self.graph.add_edge(source, destination, key=event_id, **attributes)

    @property
    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def temporal_neighborhood(
        self,
        node: str,
        *,
        timestamp: Optional[float] = None,
        window_seconds: Optional[float] = None,
        radius: int = 1,
        direction: str = "both",
    ) -> nx.MultiDiGraph:
        """Return a bounded-radius neighborhood filtered by edge time."""
        if radius < 0:
            raise ValueError("radius cannot be negative")
        if direction not in {"both", "in", "out"}:
            raise ValueError("direction must be 'both', 'in', or 'out'")
        if node not in self.graph:
            return nx.MultiDiGraph()
        selected = {node}
        frontier = {node}
        for _ in range(radius):
            neighbors = set()
            for current in frontier:
                if direction in {"both", "in"}:
                    neighbors.update(self.graph.predecessors(current))
                if direction in {"both", "out"}:
                    neighbors.update(self.graph.successors(current))
            neighbors -= selected
            selected.update(neighbors)
            frontier = neighbors

        result = nx.MultiDiGraph()
        for selected_node in selected:
            result.add_node(selected_node, **self.graph.nodes[selected_node])
        for source, destination, key, attributes in self.graph.edges(
            selected, keys=True, data=True
        ):
            if source not in selected or destination not in selected:
                continue
            if timestamp is not None and window_seconds is not None:
                if abs(attributes["timestamp"] - timestamp) > window_seconds:
                    continue
            result.add_edge(source, destination, key=key, **attributes)
        return result

    def structural_features(
        self,
        node: str,
        *,
        timestamp: Optional[float] = None,
        window_seconds: Optional[float] = None,
        radius: int = 1,
    ) -> dict[str, Any]:
        """Summarize bounded temporal degree, neighboring types, and event labels."""
        neighborhood = self.temporal_neighborhood(
            node,
            timestamp=timestamp,
            window_seconds=window_seconds,
            radius=radius,
        )
        if node not in neighborhood:
            return {
                "in_degree": 0,
                "out_degree": 0,
                "incoming_event_types": {},
                "outgoing_event_types": {},
                "neighbor_types": {},
                "node_type": "unknown",
            }
        incoming = Counter(
            data["event_type"]
            for _, _, data in neighborhood.in_edges(node, data=True)
        )
        outgoing = Counter(
            data["event_type"]
            for _, _, data in neighborhood.out_edges(node, data=True)
        )
        neighbors = set(neighborhood.predecessors(node)) | set(
            neighborhood.successors(node)
        )
        neighbor_types = Counter(
            neighborhood.nodes[item].get("entity_type_normalized", "unknown")
            for item in neighbors
        )
        return {
            "in_degree": neighborhood.in_degree(node),
            "out_degree": neighborhood.out_degree(node),
            "incoming_event_types": dict(incoming),
            "outgoing_event_types": dict(outgoing),
            "neighbor_types": dict(neighbor_types),
            "node_type": neighborhood.nodes[node].get(
                "entity_type_normalized", "unknown"
            ),
        }

    def process_ancestors(
        self,
        process_id: str,
        *,
        before_timestamp: Optional[float] = None,
        max_depth: int = 20,
    ) -> list[str]:
        """Trace process parents through observed FORK/CLONE edges only."""
        if max_depth < 0:
            raise ValueError("max_depth cannot be negative")
        if process_id not in self.graph:
            return []
        ancestors = []
        visited = {process_id}
        frontier = [process_id]
        for _ in range(max_depth):
            parents = []
            for child in frontier:
                for parent, _, _, data in self.graph.in_edges(
                    child, keys=True, data=True
                ):
                    if data.get("event_type") not in {"FORK", "CLONE"}:
                        continue
                    if before_timestamp is not None and data["timestamp"] > before_timestamp:
                        continue
                    if parent not in visited and canonical_entity_type(
                        self.graph.nodes[parent].get("entity_type", "unknown")
                    ) == "process":
                        parents.append(parent)
            if not parents:
                break
            frontier = sorted(set(parents) - visited)
            if not frontier:
                break
            for parent in frontier:
                ancestors.append(parent)
                visited.add(parent)
        return ancestors

    def temporal_paths(
        self,
        source: str,
        destination: str,
        *,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        cutoff: int = 6,
    ) -> list[list[str]]:
        """Enumerate directed paths whose edges can be ordered in time."""
        if cutoff < 1:
            raise ValueError("cutoff must be positive")
        if source not in self.graph or destination not in self.graph:
            return []
        paths = []
        for path in nx.all_simple_paths(self.graph, source, destination, cutoff=cutoff):
            last_time = start_time
            valid = True
            for left, right in zip(path, path[1:]):
                candidate_times = sorted(
                    data["timestamp"]
                    for data in self.graph.get_edge_data(left, right, default={}).values()
                    if (last_time is None or data["timestamp"] >= last_time)
                    and (end_time is None or data["timestamp"] <= end_time)
                )
                if not candidate_times:
                    valid = False
                    break
                last_time = candidate_times[0]
            if valid:
                paths.append(path)
        return paths


class TemporalGraphScorer:
    """Typed, directed graph candidate scoring with historical relation counts."""

    def __init__(self, provenance_graph: TemporalProvenanceGraph) -> None:
        self.provenance_graph = provenance_graph
        self.relation_counts: Counter[tuple[str, str, str]] = Counter()
        self.known_event_types: set[str] = set()
        self.out_neighbors = {
            node: set(provenance_graph.graph.successors(node))
            for node in provenance_graph.graph
        }
        self.in_neighbors = {
            node: set(provenance_graph.graph.predecessors(node))
            for node in provenance_graph.graph
        }
        self._topology_cache: dict[tuple[str, str], tuple[float, float, float]] = {}
        self._relation_score_cache: dict[tuple[str, str, str], float] = {}
        self._edge_time_cache: dict[tuple[str, str, str], tuple[float, ...]] = {}
        for source, destination, data in provenance_graph.graph.edges(data=True):
            event_type = str(data["event_type"])
            self.known_event_types.add(event_type)
            self.relation_counts[
                (source, event_type, destination)
            ] += 1
        for relation, count in self.relation_counts.items():
            self._relation_score_cache[relation] = count / (1.0 + count)
        edge_times: dict[tuple[str, str, str], list[float]] = {}
        for source, destination, data in provenance_graph.graph.edges(data=True):
            relation = (source, str(data["event_type"]), destination)
            edge_times.setdefault(relation, []).append(float(data["timestamp"]))
        self._edge_time_cache = {
            relation: tuple(times) for relation, times in edge_times.items()
        }

    def _topology_scores(self, source_id: str, destination_id: str) -> tuple[float, float, float]:
        key = (source_id, destination_id)
        if key in self._topology_cache:
            return self._topology_cache[key]
        shared = self.out_neighbors.get(source_id, set()) & self.in_neighbors.get(
            destination_id, set()
        )
        union = self.out_neighbors.get(source_id, set()) | self.in_neighbors.get(
            destination_id, set()
        )
        adamic = sum(
            1.0
            / math.log(
                max(
                    2,
                    len(self.in_neighbors.get(node, set()))
                    + len(self.out_neighbors.get(node, set())),
                )
            )
            for node in shared
        )
        result = (
            len(shared) / (1.0 + len(shared)),
            len(shared) / len(union) if union else 0.0,
            adamic / (1.0 + adamic),
        )
        self._topology_cache[key] = result
        return result

    def score(
        self,
        event_type: str,
        source_id: str,
        destination_id: str,
        *,
        timestamp: Optional[float] = None,
        interval: Optional[tuple[float, float]] = None,
    ) -> dict[str, float]:
        graph = self.provenance_graph.graph
        source_type = graph.nodes[source_id].get("entity_type", "unknown") if source_id in graph else "unknown"
        destination_type = graph.nodes[destination_id].get("entity_type", "unknown") if destination_id in graph else "unknown"
        compatible = event_types_compatible(event_type, source_type, destination_type)
        if not compatible:
            return {
                "common_neighbors": 0.0,
                "jaccard": 0.0,
                "adamic_adar": 0.0,
                "temporal_proximity": 0.0,
                "entity_compatibility": 0.0,
                "relationship_frequency": 0.0,
            }

        common_score, jaccard, adamic_score = self._topology_scores(
            source_id, destination_id
        )
        relation = (source_id, event_type.upper(), destination_id)
        relation_score = self._relation_score_cache.get(relation, 0.0)
        edge_times = self._edge_time_cache.get(relation, ())
        if interval is not None and interval[1] >= interval[0]:
            midpoint = (interval[0] + interval[1]) / 2.0
            scale = max(interval[1] - interval[0], 1e-9)
            nearest = min(
                (abs((timestamp if timestamp is not None else midpoint) - value) for value in edge_times),
                default=scale,
            )
            temporal = max(0.0, 1.0 - min(1.0, nearest / scale))
        elif timestamp is not None and edge_times:
            temporal = 1.0 / (1.0 + min(abs(timestamp - value) for value in edge_times))
        else:
            temporal = 0.0

        return {
            "common_neighbors": common_score,
            "jaccard": jaccard,
            "adamic_adar": adamic_score,
            "temporal_proximity": temporal,
            "entity_compatibility": 1.0,
            "relationship_frequency": relation_score,
        }

    def candidate_types(self, source_id: str, destination_id: str) -> list[str]:
        """Return event labels compatible with endpoint types and observed patterns."""
        graph = self.provenance_graph.graph
        source_type = graph.nodes[source_id].get("entity_type", "unknown") if source_id in graph else "unknown"
        destination_type = graph.nodes[destination_id].get("entity_type", "unknown") if destination_id in graph else "unknown"
        compatible = [
            event_type
            for event_type in self.known_event_types
            if event_types_compatible(event_type, source_type, destination_type)
        ]
        return sorted(compatible)


def temporal_neighborhood_events(
    graph: TemporalProvenanceGraph,
    entity_id: str,
    *,
    start_time: float,
    end_time: float,
) -> list[Any]:
    """Collect event records in an entity's one-hop temporal neighborhood."""
    if end_time < start_time:
        raise ValueError("end_time must be >= start_time")
    neighborhood = graph.temporal_neighborhood(
        entity_id, timestamp=(start_time + end_time) / 2, window_seconds=(end_time - start_time) / 2
    )
    events = [
        data["event"]
        for _, _, data in neighborhood.edges(data=True)
        if start_time <= data["timestamp"] <= end_time
    ]
    return sorted(events, key=lambda event: float(_event_value(event, "timestamp")))
