# P2 - Multimodal Detection Proof Pipeline

P2 is the cost-insensitive detection pipeline for proving that a compact 1D detector can localize events and classify particle size from a richer multimodal signal representation. The current model family is `TCN + FCOS-1D`, with `unclear` labels treated as localizable events whose class loss is masked.

## Layout

- `p2/` reusable package code for features, datasets, model helpers, evaluation, thresholding, and calibration.
- `build_feature_cache.py`, `train_p2_detection.py`, `evaluate_p2_thresholds.py`, and calibration/audit scripts are compatibility CLIs. Keep using their existing paths and flags.
- `configs/p2_v0_tcn_fcos_multimodal.yaml` is the first runnable configuration target.
- `tests/` contains source-only unit tests that do not require the generated datasets.
- `docs/P2_DETECTION_PIPELINE_PLAN.md` contains the full proof plan.
- `docs/EXPERIMENT_LOG.md` contains historical local run summaries and analysis.
- `docs/P2_EVIDENCE_GATE.md` and `run_p2_evidence_gate.sh` define the next
  readiness gate before expensive proof training.
- `docs/P2_AUGMENTATION_ROADMAP.md` tracks augmentation themes,
  implementation plans, literature leads, and measured results.
- `run_p2_hard_c1_ablation.sh` isolates hard-C1 component failures across raw,
  plain multimodal, event-aux, scale-ordinal, and class-balanced variants.
- `run_p2_event_gate_tuning.sh` tunes event-aux score fusion/gating after the
  hard-C1 ablation, then retrains only the selected gate modes.
- `run_p2_class_disambiguation_tuning.sh` starts from the retained event-gate
  candidate and tunes per-class thresholds/event-class auxiliary scoring.

## Artifact Policy

Generated caches, checkpoints, reports, and visual audits are local artifacts, not source. The previous local `data/` and `results/` folders were quarantined under `../P2_artifacts/legacy_snapshot/`. New generated outputs should go under `data/` or `results/`, which are ignored by `.gitignore`. Keep only tiny deterministic fixtures in `tests/fixtures/` if needed.

## Data Convention

`P0/data/processed/dataset_Particles2SNR_F_dual_clean_candidate_c1_yolo_trainval`
is the source of truth for current hard-C1 P2 experiments. P2 models should not
train directly from that source tree; they should train from feature caches
built by `build_feature_cache.py`.

Use `P2/data/p2_c1_multimodal_dual_clean_candidate_v0` as the standard training
cache and `P2/data/p2_c1_multimodal_dual_clean_candidate_gate_v0` as the
evidence-gate cache. Rebuild those caches from the P0 source when cache
provenance is unclear.

## Setup

From the repository root that contains `P0`, `P1`, and `P2`:

```bash
P0/venv/bin/python -m pip install -r P2/requirements.txt
```

The CLIs expect `P1/detseg` to be importable; `p2.bootstrap.ensure_p1_on_path()` centralizes that setup. For tests, use `PYTHONPATH=.` from the parent directory, or `PYTHONPATH=..` from inside `P2`.

## Smoke Commands

From the parent repository root:

```bash
P0/venv/bin/python P2/build_feature_cache.py \
  --source P0/data/processed/dataset_Particles2SNR_F_dual_clean_candidate_c1_yolo_trainval \
  --output P2/data/p2_c1_multimodal_smoke \
  --config P2/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --background-source P0/data/processed/Noise \
  --background-fraction 0.25 \
  --max-per-split 8 \
  --visual-audit-samples 6 \
  --overwrite

P0/venv/bin/python P2/verify_feature_cache.py \
  --root P2/data/p2_c1_multimodal_smoke

PYTHONPATH=. P0/venv/bin/python P2/train_p2_detection.py \
  --data-dir P2/data/p2_c1_multimodal_smoke \
  --output-dir P2/results/p2_smoke_train \
  --channels signal,hilbert_envelope \
  --epochs 1 \
  --batch-size 4 \
  --num-workers 0 \
  --param-budget 100000 \
  --run-id smoke
```

The smoke run validates plumbing only. It is too small for performance claims.

## Tests

From inside `P2`:

```bash
PYTHONPATH=.. python3 -m pytest -q
```

From the parent directory:

```bash
PYTHONPATH=. python3 -m pytest -q P2/tests
```

## Evidence Gate

From the parent repository root, run:

```bash
bash P2/run_p2_evidence_gate.sh
```

The evidence gate requires CUDA by default. If it reports that CUDA is hidden
from the current execution namespace, rerun the same command with
escalated/GPU-visible execution. For deliberate CPU smoke testing only:

```bash
P2_ALLOW_CPU=1 EPOCHS=1 bash P2/run_p2_evidence_gate.sh
```

The gate writes audits, caches, runs, calibration reports, and a final
`evidence_gate_summary.{json,md}` under `P2/results/`.

For the hard-C1 ablation matrix, run:

```bash
bash P2/run_p2_hard_c1_ablation.sh
```

For a CPU smoke of the same path, use:

```bash
P2_ALLOW_CPU=1 EPOCHS=1 SEEDS="42" bash P2/run_p2_hard_c1_ablation.sh
```

The hard-C1 ablation writes `hard_c1_ablation_summary.{json,md,csv}` and a
`long_event_inspection/` report under its output directory.

For the event-gate tuning pass, run:

```bash
bash P2/run_p2_event_gate_tuning.sh
```

To run only the post-hoc Stage A score-mode sweep and skip GPU retraining:

```bash
RUN_STAGE_B=0 bash P2/run_p2_event_gate_tuning.sh
```

The event-gate pass writes `event_gate_tuning_summary.{json,md,csv}` and
`selected_stage_a_modes.json` under `P2/results/p2_event_gate_tuning/`.

For the class-disambiguation pass, run:

```bash
bash P2/run_p2_class_disambiguation_tuning.sh
```

To run only the cheap per-class calibration stage and skip GPU retraining:

```bash
RUN_STAGE_B=0 bash P2/run_p2_class_disambiguation_tuning.sh
```

The class-disambiguation pass writes
`class_disambiguation_tuning_summary.{json,md,csv}` under
`P2/results/p2_class_disambiguation_tuning/`.

## GPU Access

Before long P2 training, check GPU visibility:

```bash
PYTHONPATH=. P0/venv/bin/python P2/check_gpu_access.py --require-cuda
```

If normal execution says CUDA is unavailable but the machine has an NVIDIA GPU,
the common issue is that `/dev/nvidia*` is hidden in the current execution
namespace. Do not run the full evidence gate on CPU; use a GPU-visible execution
context instead.
