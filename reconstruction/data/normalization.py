"""Normalize JSON, JSONL, and CSV provenance records into a common event shape."""

from __future__ import annotations

import csv
import copy
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, TextIO


@dataclass(frozen=True)
class ProvenanceEvent:
    event_id: str
    timestamp: float
    source_id: str
    source_type: str
    event_type: str
    destination_id: str
    destination_type: str
    host_id: Optional[str] = None
    trace_id: Optional[str] = None
    status: str = "observed"
    raw_event: Optional[Mapping[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NormalizationError(ValueError):
    """Raised when an input record lacks a required field or has invalid data."""


CADETS_EVENT_MAP = {
    "EVENT_ACCEPT": "ACCEPT",
    "EVENT_BIND": "BIND",
    "EVENT_CLOSE": "CLOSE",
    "EVENT_CONNECT": "CONNECT",
    "EVENT_CREATE_OBJECT": "CREATE",
    "EVENT_CHANGE_PRINCIPAL": "CHANGE_PRINCIPAL",
    "EVENT_EXIT": "EXIT",
    "EVENT_EXECUTE": "EXECUTE",
    "EVENT_FLOWS_TO": "FLOWS_TO",
    "EVENT_FORK": "FORK",
    "EVENT_LSEEK": "SEEK",
    "EVENT_MMAP": "MMAP",
    "EVENT_MODIFY_FILE_ATTRIBUTES": "MODIFY_FILE",
    "EVENT_MODIFY_PROCESS": "MODIFY_PROCESS",
    "EVENT_OPEN": "OPEN",
    "EVENT_RENAME": "RENAME",
    "EVENT_READ": "READ",
    "EVENT_RECVFROM": "RECEIVE",
    "EVENT_RECVMSG": "RECEIVE",
    "EVENT_SENDTO": "SEND",
    "EVENT_SIGNAL": "SIGNAL",
    "EVENT_TRUNCATE": "TRUNCATE",
    "EVENT_UNLINK": "DELETE",
    "EVENT_WRITE": "WRITE",
}
CADETS_REVERSED_EVENT_TYPES = frozenset(
    {"EVENT_ACCEPT", "EVENT_RECVFROM", "EVENT_RECVMSG"}
)

_DEFAULT_FIELDS = {
    "event_id": ("event_id", "id", "_id", "uuid"),
    "timestamp": ("timestamp", "timestampNanos", "timestamp_rec", "time"),
    "source_id": ("source_id", "src_id", "src_index_id", "src_node", "subject"),
    "source_type": ("source_type", "src_type", "sourceType"),
    "event_type": ("event_type", "edge_type", "operation", "type"),
    "destination_id": (
        "destination_id",
        "dst_id",
        "dst_index_id",
        "dst_node",
        "predicateObject",
    ),
    "destination_type": ("destination_type", "dst_type", "destinationType"),
    "host_id": ("host_id", "hostname", "host"),
    "trace_id": ("trace_id", "traceId", "scenario_id"),
}


def _find_path(record: Mapping[str, Any], path: str) -> Any:
    value: Any = record
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _unwrap(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap the common CADETS CDM event envelope without discarding raw input."""
    datum = record.get("datum")
    if isinstance(datum, Mapping):
        for key, value in datum.items():
            if key.endswith(".Event") and isinstance(value, Mapping):
                return value
    return record


def _entity_id(value: Any) -> Any:
    if isinstance(value, Mapping):
        for key in ("uuid", "id", "value"):
            if key in value:
                nested = value[key]
                if isinstance(nested, Mapping):
                    return _entity_id(nested)
                return nested
        if len(value) == 1:
            return _entity_id(next(iter(value.values())))
    return value


def _entity_type(field_value: Any) -> str:
    if field_value is not None:
        return str(field_value)
    return "unknown"


def _parse_timestamp(value: Any, unit: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError("timestamp must be numeric or an ISO-8601 string")
    if isinstance(value, str):
        try:
            numeric_value = float(value)
        except ValueError:
            text = value[:-1] + "+00:00" if value.endswith("Z") else value
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.timestamp()
    else:
        numeric_value = float(value)

    chosen_unit = unit
    if chosen_unit == "auto":
        magnitude = abs(numeric_value)
        if magnitude >= 1e17:
            chosen_unit = "ns"
        elif magnitude >= 1e14:
            chosen_unit = "us"
        elif magnitude >= 1e11:
            chosen_unit = "ms"
        else:
            chosen_unit = "s"
    divisors = {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}
    if chosen_unit not in divisors:
        raise ValueError(f"unsupported timestamp unit: {chosen_unit}")
    return numeric_value / divisors[chosen_unit]


def normalize_record(
    record: Mapping[str, Any],
    *,
    index: int = 0,
    field_mappings: Optional[Mapping[str, Iterable[str]]] = None,
    event_mappings: Optional[Mapping[str, str]] = None,
    entity_types: Optional[Mapping[str, str]] = None,
    reverse_event_types: Iterable[str] = (),
    timestamp_unit: str = "auto",
) -> ProvenanceEvent:
    """Normalize one record, allowing dotted paths in configurable field mappings."""
    if not isinstance(record, Mapping):
        raise NormalizationError(f"record {index}: expected an object")

    event = _unwrap(record)
    mappings = dict(_DEFAULT_FIELDS)
    if field_mappings:
        mappings.update(
            {
                key: (paths,) if isinstance(paths, str) else tuple(paths)
                for key, paths in field_mappings.items()
            }
        )

    values: dict[str, Any] = {}
    for canonical, paths in mappings.items():
        for path in paths:
            value = _find_path(event, path)
            if value is not None:
                values[canonical] = value
                break

    values["source_id"] = _entity_id(values.get("source_id"))
    values["destination_id"] = _entity_id(values.get("destination_id"))
    missing = [
        name
        for name in ("timestamp", "source_id", "event_type", "destination_id")
        if values.get(name) is None
    ]
    if missing:
        raise NormalizationError(
            f"record {index}: missing required field(s): {', '.join(missing)}"
        )

    raw_type = str(values["event_type"]).strip()
    source_id = str(values["source_id"])
    destination_id = str(values["destination_id"])
    if raw_type.upper() in {item.upper() for item in reverse_event_types}:
        source_id, destination_id = destination_id, source_id
        values["source_type"], values["destination_type"] = (
            values.get("destination_type"),
            values.get("source_type"),
        )
    normalized_type = (event_mappings or {}).get(
        raw_type.upper(), raw_type.upper()
    )
    entity_type_map = entity_types or {}
    try:
        timestamp = _parse_timestamp(values["timestamp"], timestamp_unit)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NormalizationError(f"record {index}: invalid timestamp: {exc}") from exc

    return ProvenanceEvent(
        event_id=str(values.get("event_id", f"event_{index}")),
        timestamp=timestamp,
        source_id=source_id,
        source_type=_entity_type(values.get("source_type"))
        if source_id not in entity_type_map
        else entity_type_map[source_id],
        event_type=normalized_type,
        destination_id=destination_id,
        destination_type=_entity_type(values.get("destination_type"))
        if destination_id not in entity_type_map
        else entity_type_map[destination_id],
        host_id=None if values.get("host_id") is None else str(values["host_id"]),
        trace_id=None if values.get("trace_id") is None else str(values["trace_id"]),
        raw_event=copy.deepcopy(dict(record)),
    )


def normalize_records(
    records: Iterable[Mapping[str, Any]],
    **options: Any,
) -> list[ProvenanceEvent]:
    """Normalize records in input order and annotate errors with their record index."""
    return [
        normalize_record(record, index=index, **options)
        for index, record in enumerate(records)
    ]


def iter_records(path: str | Path):
    """Yield records from CSV, JSON arrays/objects, JSONL, or CADETS line JSON.

    CSV and line-delimited inputs are streamed. A JSON array/object is parsed as a
    single document using the standard library.
    """
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    with input_path.open("r", encoding="utf-8-sig", newline="") as stream:
        if suffix == ".csv":
            yield from (dict(row) for row in csv.DictReader(stream))
            return
        if suffix in (".jsonl", ".ndjson"):
            yield from _read_json_lines(stream)
            return
        if suffix == ".json":
            first_record = None
            for line in stream:
                if line.strip():
                    try:
                        first_record = json.loads(line)
                    except json.JSONDecodeError:
                        first_record = None
                    break
            stream.seek(0)
            if isinstance(first_record, Mapping) and not any(
                isinstance(first_record.get(key), list)
                for key in ("events", "records")
            ):
                yield from _read_json_lines(stream)
                return
            payload = json.load(stream)
            if isinstance(payload, list):
                for record in payload:
                    if not isinstance(record, Mapping):
                        raise NormalizationError("JSON array items must be objects")
                    yield dict(record)
                return
            if isinstance(payload, Mapping):
                records = payload.get("events", payload.get("records"))
                if isinstance(records, list):
                    for record in records:
                        if not isinstance(record, Mapping):
                            raise NormalizationError("events/records items must be objects")
                        yield dict(record)
                    return
                yield dict(payload)
                return
            raise NormalizationError("JSON root must be an object or array")
        raise NormalizationError(f"unsupported file extension: {suffix or '(none)'}")


def _read_json_lines(stream: TextIO):
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise NormalizationError(
                f"line {line_number}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(record, Mapping):
            raise NormalizationError(f"line {line_number}: expected a JSON object")
        yield dict(record)


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read all records from a supported input file into memory."""
    return list(iter_records(path))


def iter_normalized_file(path: str | Path, **options: Any):
    """Normalize a file incrementally, avoiding a full-file event list."""
    for index, record in enumerate(iter_records(path)):
        yield normalize_record(record, index=index, **options)


def normalize_file(path: str | Path, **options: Any) -> list[ProvenanceEvent]:
    """Read and normalize a supported input file into memory."""
    return list(iter_normalized_file(path, **options))
