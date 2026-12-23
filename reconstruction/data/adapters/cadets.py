"""Bounded ingestion of DARPA Transparent Computing CADETS CDM18 JSON lines."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from reconstruction.data.normalization import (
    CADETS_EVENT_MAP,
    CADETS_REVERSED_EVENT_TYPES,
    NormalizationError,
    ProvenanceEvent,
    normalize_record,
)


_ENTITY_TYPES = {
    "Subject": "process",
    "FileObject": "file",
    "NetFlowObject": "network",
}


@dataclass(frozen=True)
class CadetsLoadReport:
    events: tuple[ProvenanceEvent, ...]
    raw_event_records: int
    valid_events: int
    rejected_events: int
    rejection_reasons: dict[str, int]
    unique_entities: dict[str, int]
    supported_event_types: dict[str, int]
    entity_type_counts: dict[str, int]
    source_path: str


def _iter_tar_json_lines(path: Path, member_name: Optional[str] = None) -> Iterator[dict[str, Any]]:
    import tarfile

    mode = "r|gz" if path.name.endswith(".gz") or path.suffix == ".tgz" else "r|*"
    with tarfile.open(path, mode) as archive:
        for member in archive:
            if not member.isfile() or (
                member_name is not None and Path(member.name).name != member_name
            ):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            for line in stream:
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise NormalizationError(
                        f"invalid JSON in archive member {member.name}"
                    )
                if not isinstance(record, dict):
                    raise NormalizationError(
                        f"non-object JSON record in archive member {member.name}"
                    )
                yield record
            return
    raise NormalizationError(
        f"archive does not contain requested member: {member_name or '(first file)'}"
    )


def _iter_json_lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise NormalizationError(
                    f"line {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise NormalizationError(f"line {line_number}: expected an object")
            yield record


def iter_cadets_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Iterate raw CDM records from a JSON-lines file or `.tar.gz` archive."""
    input_path = Path(path)
    if input_path.name.endswith((".tar.gz", ".tgz")):
        yield from _iter_tar_json_lines(input_path)
    else:
        yield from _iter_json_lines(input_path)


def _datum_payload(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    datum = record.get("datum")
    if not isinstance(datum, dict) or not datum:
        return "", {}
    key, payload = next(iter(datum.items()))
    if not isinstance(payload, dict):
        return key.rsplit(".", 1)[-1], {}
    return key.rsplit(".", 1)[-1], payload


def load_cadets_events(
    path: str | Path,
    *,
    max_valid_events: Optional[int] = None,
    max_raw_records: Optional[int] = None,
) -> CadetsLoadReport:
    """Normalize CADETS events from a bounded prefix and collect entity types.

    The source is not modified. Records that cannot be represented by the common
    required event shape are counted as rejected. A caller may cap either raw
    records or valid events for manageable local CPU experiments.
    """
    if max_valid_events is not None and max_valid_events < 1:
        raise ValueError("max_valid_events must be positive")
    if max_raw_records is not None and max_raw_records < 1:
        raise ValueError("max_raw_records must be positive")
    input_path = Path(path)
    entity_types: dict[str, str] = {}
    entity_counts: Counter[str] = Counter()
    events = []
    raw_event_records = rejected = raw_records = 0
    rejection_reasons: Counter[str] = Counter()

    for record in iter_cadets_records(input_path):
        raw_records += 1
        if max_raw_records is not None and raw_records > max_raw_records:
            break
        record_type, payload = _datum_payload(record)
        if record_type in _ENTITY_TYPES:
            entity_id = payload.get("uuid")
            if entity_id is not None:
                entity_types[str(entity_id)] = _ENTITY_TYPES[record_type]
                entity_counts[_ENTITY_TYPES[record_type]] += 1
            continue
        if record_type != "Event":
            continue
        raw_event_records += 1
        try:
            event = normalize_record(
                record,
                index=raw_event_records - 1,
                event_mappings=CADETS_EVENT_MAP,
                entity_types=entity_types,
                reverse_event_types=CADETS_REVERSED_EVENT_TYPES,
                timestamp_unit="auto",
            )
        except NormalizationError as error:
            rejected += 1
            rejection_reasons[str(error).split(":", 1)[-1].strip()] += 1
            continue
        # CDM Event.subject is a process even when its Subject record has not
        # appeared in the bounded prefix yet.
        if event.source_type == "unknown":
            event = ProvenanceEvent(
                **{**event.to_dict(), "source_type": "process"}
            )
            entity_types[event.source_id] = "process"
        events.append(event)
        if max_valid_events is not None and len(events) >= max_valid_events:
            break
    unique_by_type: Counter[str] = Counter()
    for entity_type in set(entity_types.values()):
        unique_by_type[entity_type] = sum(
            value == entity_type for value in entity_types.values()
        )
    event_type_counts = Counter(event.event_type for event in events)
    return CadetsLoadReport(
        events=tuple(events),
        raw_event_records=raw_event_records,
        valid_events=len(events),
        rejected_events=rejected,
        rejection_reasons=dict(rejection_reasons),
        unique_entities=dict(unique_by_type),
        supported_event_types=dict(event_type_counts),
        entity_type_counts=dict(entity_counts),
        source_path=str(input_path),
    )
