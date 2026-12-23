# V4 real-data model package

This directory is the primary model package for the reconstruction application.

## Architecture and checkpoint

The package's `model_source_v4.py`, `model_config_v4.json`, both V4
vocabularies, and `reconstruction_model_v4.pth` are loaded together. The
architecture is `HybridReconstructionModelV4`: 32-dimensional event/source/
destination embeddings, a 6-to-64-to-32 graph encoder, a two-layer
bidirectional GRU with 64 hidden units per direction, and count/type/entity/
position prediction heads. Configuration vocabulary sizes are 21 events, 5
source types, and 5 destination types, with up to 5 missing-event slots.

The checkpoint is a raw 39-tensor state dictionary and loads with
`strict=True`. Inference is CPU-only; no local training or architecture change
is performed. V4 reserves vocabulary index 0 for `PAD` and index 1 for
`UNKNOWN`.

## Input preparation and provenance

The export contains vocabularies but no preprocessing implementation or
graph-feature ordering metadata. The adapter maps normalized CADETS event types
to V4 event tokens and uses the existing graph scorer's common-neighbor,
Jaccard, Adamic–Adar, temporal-proximity, compatibility, and relationship-
frequency values. The exported package does not provide enough information to
verify that feature contract against the original training pipeline.

The package is named `v4_real` and supplied as the real-data model. However,
the archive contains no model card, training manifest, or dataset provenance
file to independently verify its training data. V4 is the only bundled model
package.

The exported model predicts entity types, not entity identifiers, so inferred
IDs remain `UNKNOWN`. It also applies the same classifier heads to every
missing-event slot, resulting in identical slot logits and positions. The
adapter retains those checkpoint outputs rather than changing the architecture.

## Run and replace

```commandline
python -m reconstruction.cli run datasets/samples/cadets_e3_official_2_sample.jsonl --format normalized --algorithm neural --strategy random --missing-ratio 0.2 --output results/cadets-prefix-experiment/v4-neural-run.json
```

V4 is the default for `--algorithm neural`. `--model-dir` can select another
V4-compatible package that follows the same architecture/config/vocabulary
contract. A different architecture or feature contract needs a matching
adapter.
