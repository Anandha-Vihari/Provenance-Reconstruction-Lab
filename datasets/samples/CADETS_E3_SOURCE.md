# CADETS E3 development sample

The JSONL sample in this directory contains 1,000 normalized events selected from the start of the official DARPA Transparent Computing CADETS E3 topic `ta1-cadets-e3-official-2`.

## Source and acquisition

- DARPA E3 release manifest and public-domain statement: [Transparent Computing `README-E3.md`](https://github.com/darpa-i2o/Transparent-Computing/blob/master/README-E3.md).
- Official E3 data Drive root linked by DARPA: [E3 data release](https://drive.google.com/drive/folders/1QlbUFWAGq3Hpl8wVdzOdIoZLFxkII4EK).
- CADETS folder and shard listing: [CADETS archives](https://drive.google.com/drive/folders/179uDuz62Aw61Ehft6MoJCpPeBEz16VFy).
- Selected archive: [`ta1-cadets-e3-official-2.json.tar.gz`](https://drive.google.com/file/d/1EycO23tEvZVnN3VxOHZ7gdbSCwqEZTI1/view), listed by Drive as 341.6 MB compressed. Its tar header reports a 4,299,097,329-byte JSON-lines member.

Only the first 32 MiB of the archive was fetched. The sample was produced from the first 1,000 valid events encountered; the archive itself was not fully downloaded or retained. The sample preserves each original CDM event under `raw_event`. DARPA's release README states the released data is public domain.

## Bounded-prefix validation

| Measure | Result |
| --- | ---: |
| Raw CDM Event records inspected before reaching 1,000 valid events | 1,134 |
| Valid normalized events retained | 1,000 |
| Rejected records | 134 |
| Rejected for missing destination identifier | 133 |
| Rejected for missing source identifier | 1 |
| Distinct entity identifiers defined in the inspected prefix | 143 |
| Process identifiers | 18 |
| File identifiers | 118 |
| Network identifiers | 7 |

These are counts for this bounded prefix only, not for the complete CADETS dataset. All 23 normalized event labels in the sample are recorded in the corresponding experiment input summary. Entity counts are based on definitions seen before the sample cutoff. The sample has no explicit per-event trace ID, so experiments use chronological, non-overlapping train/validation/test partitions.
