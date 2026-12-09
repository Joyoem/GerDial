# GerDial Research Archive

Snapshot: GerDial_20261209_205725

## Research scope

Dialectal automatic speech recognition,
standard-language preference, linguistic variation,
acoustic evidence and textual context.

## Snapshot coverage

Total files: 1509

Original bytes: 2272294307

| Family | Description | Files | Original MiB |
|---|---|---:|---:|
| 01_grounding | Parallel audio factorial and strict validation | 62 | 25.07 |
| 02_free_decode | Full-corpus and remaining-cohort ASR decoding | 104 | 247.45 |
| 03_full_mechanism | Full-corpus candidate probability and interaction analysis | 74 | 310.05 |
| 04_context_intervention | Local prefix and textual context interventions | 32 | 45.75 |
| 05_cross_architecture | Whisper, CTC, Qwen and architecture comparisons | 227 | 65.96 |
| 06_component_intervention | Activation patching, attribution and component ablation | 280 | 263.07 |
| 07_linguistic_evaluation | Linguistic features, annotation and metric validation | 44 | 47.80 |
| 08_language_models | External language models, N-best and donor analysis | 213 | 1118.65 |
| 09_other_outputs | Historical and uncategorized experiment outputs | 146 | 37.62 |
| 90_logs | Execution logs, including historical failures | 172 | 3.17 |
| 91_scripts | Experimental implementations and configurations | 146 | 1.57 |
| 92_audits | Inventory and data-integrity audit reports | 9 | 0.88 |

## Important experiment families

Grounding factorial: discovery and strict validation.

Full-corpus decoding: SwissDial, ArchiMob, LIA,
ROG and SKN across Whisper checkpoints.

Mechanism analysis: candidate likelihoods,
audio controls and textual context interactions.

Architecture comparison: Whisper, XLS-R CTC
and Qwen ASR experiments.

Linguistic analysis: reference geometry,
orthographic candidate inventories and annotation tasks.

Component experiments: layerwise attribution,
attention patching, modulation and ablation.

## Navigation

FILE_INDEX.csv maps every source file to its
archive, original path, size and SHA-256 checksum.

Original relative paths are preserved.

Archive classification is filename-based.
Files not matched by the rules are retained.

## Scientific limitations

Historical failures, partial files, smoke tests
and exploratory experiments are intentionally retained.

Archive inclusion does not establish scientific validity.
Inspect experiment-specific configurations and limitations.

## Restoration

1. Download all archives and checksum files.
2. Run sha256sum -c SHA256SUMS.
3. Extract archives into an empty recovery directory.
4. Verify restored files using FILE_INDEX.csv.

## Access

Internal research backup.
Dataset licenses and privacy restrictions apply.
Raw dataset directories and model caches are not
deliberately included.
