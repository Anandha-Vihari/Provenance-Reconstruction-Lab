# Robust Reconstruction of Cyber Attack Sequences from Incomplete Host Provenance Logs

This repository contains a local research prototype for robust reconstruction
of cyber attack sequences from incomplete host provenance logs.

The prototype includes a small normalized sample from the public-domain DARPA
CADETS E3 release and a supplied V4 checkpoint whose training-data provenance
is undocumented. See the sample's
[source notes](datasets/samples/CADETS_E3_SOURCE.md) and the model limitations
below. Original DARPA and StreamSpot source materials are not included.


## Missing-event reconstruction extension

The `reconstruction/` package provides CPU-friendly provenance reconstruction. It reads
normalized events or supported CADETS records, creates a directed temporal
NetworkX graph, and evaluates inferred events against held-out records.

### Architecture

- **React 19 + Vite dashboard** for uploads, demo controls, metrics, visualizations,
  comparisons, and report downloads.
- **FastAPI local service** for normalization and reconstruction. Direct mode
  processes the complete upload; evaluation mode performs chronological
  splitting, controlled deletion, reconstruction, and scoring. Uploads are
  limited to 20 MiB / 5,000 records and temporary upload files are removed
  after parsing.
- **Reconstruction engine** with Markov transitions, Needleman–Wunsch historical
  alignment, typed temporal-graph features, and bounded beam search.
- **V4 CPU adapter** loads the supplied experimental checkpoint, architecture,
  configuration, and vocabularies together. No model is retrained at startup.
- **GRU event-type adapter** loads `best_gru_model.pth` as a separate six-event
  masked-type reranker. It predicts event-type probabilities only; it does not
  predict gaps, timestamps, entities, or missing-event counts.

The active GRU package is **GRU-CADETS-V2**, loaded from the separately bundled
V2 checkpoint. It replaces V1 for the GRU-assisted method. In an identical
49,994-window CADETS test, V2 reached 87.53% top-1 event-type accuracy and
99.70% top-3 accuracy, compared with V1's 87.50% and 99.65%. These scores test
event-type prediction only and are not missing-event reconstruction metrics.

### Algorithms

The app prefers **GRU-assisted** reconstruction when the GRU package loads; if
the GRU package is unavailable, it selects **Statistical + graph hybrid**. V4
remains a separate experimental option. Direct review
is the default mode. Model-based options require a working PyTorch runtime.
Available algorithms are:

- **Combined** — Markov/alignment/graph candidates reranked by V4 event/entity
  type-head scores when the configurable V4 gap-score gate passes.
- **GRU-assisted** — Markov/alignment/graph candidates reranked by the GRU
  event-type probability distribution.
- **Markov chain** — transition-based candidate generation with a no-event option.
- **V4 only** — the exported model's count and event/entity heads.
- **Statistical + graph hybrid** — existing Markov, alignment, graph, and
  temporal candidate score.
- **Sequence alignment** — historical sequence alignment candidates.
- **Temporal graph** — typed structural and temporal link candidates.

Combined defaults are a 0.01 V4 gap-score gate and a 0.30 candidate-score
cutoff. The fixed V4 score blend weight is 0.15. These candidate scores are
uncalibrated ranking values, not probabilities. V4 shares its type heads across
output slots, so its outputs are sequence-level ranking signals rather than
independent predictions for each gap. **Combined** can also apply the separate
GRU event-type distribution to the same candidates; the GRU confidence is not a
gap or missing-event probability.

### Windows installation and launch

Install Python 3.10+ and Node.js/npm, then run the launcher from the repository
root in PowerShell:

```powershell
.\start.bat
```

`start.bat` uses the active `python` on PATH, installs only
`backend\requirements.txt` and the frontend's npm dependencies, then starts the
API and Vite development server in separate windows and opens
`http://127.0.0.1:5173`. Setup requires network access. PyTorch is a backend
dependency; if Windows blocks its DLL, the API starts in statistical-only mode.
V4 and Combined methods are unavailable until the OS policy allows the DLL to
load.
If you prefer manual startup, install the dependencies first:

```powershell
python -m pip install -r backend\requirements.txt
npm.cmd --prefix frontend install
```

Then run these from separate terminals:

```powershell
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
npm.cmd --prefix frontend run dev
```

### Demonstration and usage

**Direct reconstruction** is the normal upload workflow. It sends every valid
uploaded event to the selected algorithm without train/validation/test
splitting or artificial deletion. Statistical transitions are fitted from the
uploaded observed sequence; neural and combined modes load the existing V4
checkpoint. Since no ground truth is supplied, accuracy metrics and withheld
event panels are omitted. The complete reconstructed sequence and runtime are
still included in the downloadable reports.

Choose **Evaluation** when measuring performance. It preserves the existing
trace split, controlled deletion strategy, optional algorithm comparison, and
ground-truth scoring.

Select **Run the real CADETS demo** for a one-click run using the bundled
1,000-event real-data sample in Evaluation mode: Combined mode, 20% consecutive
deletion, and a same-input comparison of Combined, Markov, and V4-only. The
dashboard also supports normalized JSON/JSONL/NDJSON/CSV uploads and raw
CADETS records.

The timeline distinguishes observed and inferred events; the directed graph
shows relationships from the reconstructed output only. Evaluation sequence
panels label the original reference, observed input, and reconstructed output;
direct mode shows the complete uploaded input and reconstructed output. JSON
and CSV reports include the reconstructed sequence; evaluation reports also
include measured metrics and actual withheld events. Withheld events are never
supplied to reconstruction.

CLI examples:

```powershell
python -m reconstruction.cli stats datasets\samples\cadets_e3_official_2_sample.jsonl --format normalized
python -m reconstruction.cli run datasets\samples\cadets_e3_official_2_sample.jsonl --format normalized --algorithm combined --strategy continuous --missing-ratio 0.2 --model-gap-threshold 0.01 --confidence-threshold 0.3 --output results\combined-demo.json
python -m reconstruction.cli experiment datasets\samples\cadets_e3_official_2_sample.jsonl --format normalized --output-dir results\cadets-prefix-experiment
```

### Measured demonstration and limitations

On the fixed seed-7 chronological split (700 train / 150 validation / 150 test),
the 20% consecutive-deletion test withheld 30 of the 150 test events. The
recorded same-split results were:

| Mode | Inferred | Precision | Recall | F1 | Type accuracy | Edge F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 22 | 0.273 | 0.200 | 0.231 | 0.333 | 0.000 |
| Markov chain | 95 | 0.316 | 1.000 | 0.480 | 0.133 | 0.000 |
| V4 only | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Detection matches are one-to-one timestamps within two seconds; event type and
entity/edge recovery are scored separately. Combined recovered six timestamp
matches, two event types, and no exact endpoints. Its validation no-deletion
control also produced false insertions. These results demonstrate the app and
evaluation workflow, not reliable or calibrated forensic reconstruction.
See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for recorded experiment
details. Reconstruction reports are generated locally under `results/` and are
intentionally excluded from the delivered source tree.

The V4 export has no training-data manifest or included preprocessing
implementation; do not assume it was trained on real CADETS data. V4 is the
only bundled model package. No original StreamSpot implementation
code is included. Check the original repository's license before obtaining or
reusing its source.
The bundled sample's source and acquisition notes are in
[datasets/samples/CADETS_E3_SOURCE.md](datasets/samples/CADETS_E3_SOURCE.md).
