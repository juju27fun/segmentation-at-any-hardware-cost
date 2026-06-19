# P2 - Multimodal Detection Proof Pipeline

P2 is the cost-insensitive detection pipeline for proving that a compact 1D detector can localize events and classify particle size from a richer multimodal signal representation. The current model family is `TCN + FCOS-1D`, with `unclear` labels treated as localizable events whose class loss is masked.

## Layout

- `p2/` reusable package code for features, datasets, model helpers, evaluation, thresholding, and calibration.
- `build_feature_cache.py`, `train_p2_detection.py`, `evaluate_p2_thresholds.py`, and calibration/audit scripts are compatibility CLIs. Keep using their existing paths and flags.
- `configs/p2_v0_tcn_fcos_multimodal.yaml` is the first runnable configuration target.
- `tests/` contains source-only unit tests that do not require the generated datasets.
- `docs/P2_DETECTION_PIPELINE_PLAN.md` contains the full proof plan.
- `docs/EXPERIMENT_LOG.md` contains historical local run summaries and analysis.

## Artifact Policy

Generated caches, checkpoints, reports, and visual audits are local artifacts, not source. The previous local `data/` and `results/` folders were quarantined under `../P2_artifacts/legacy_snapshot/`. New generated outputs should go under `data/` or `results/`, which are ignored by `.gitignore`. Keep only tiny deterministic fixtures in `tests/fixtures/` if needed.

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
  --source P1/yolo_dataset_Particles2SNR_F_c1_4class_lim10_trainval \
  --output P2/data/p2_c1_multimodal_smoke \
  --config P2/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --background-source P0/data/Noise \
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
