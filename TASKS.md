# P2 Active Task Checklist

## 1. Codebase Hygiene

- [x] Quarantine generated `data/` and `results/` artifacts under `../P2_artifacts/legacy_snapshot/`.
- [x] Add local ignore rules for generated caches, checkpoints, reports, and scratch outputs.
- [x] Add a minimal dependency file for runtime and test setup.
- [x] Split reusable feature, dataset, model, evaluation, threshold, and calibration helpers into `p2/`.
- [x] Preserve existing CLI script paths and flags for compatibility.
- [x] Move historical README result tables into `docs/EXPERIMENT_LOG.md`.

## 2. Data Gate

- [ ] Run strict audit on the sanity dataset `../P1/yolo_dataset_v3`.
- [ ] Run strict or best-available audit on the hard C1 source dataset `P0/data/processed/dataset_Particles2SNR_F_dual_clean_candidate_c1_yolo_trainval`.
- [x] Confirm all split counts from files for the smoke cache path.
- [x] Confirm class ids and isolate `unclear` as the ignore-class id in the P2 loader.
- [x] Add background/no-event windows from real noise for the smoke cache path.
- [x] Audit class label and feature distributions on the full P2 cache.

## 3. Feature Cache

- [x] Build full training cache `P2/data/p2_c1_multimodal_dual_clean_candidate_v0` from the P0 source without mutating source datasets.
- [x] Cache channels as float32 arrays with shape `(C, L)`.
- [x] Store train-channel normalization statistics.
- [x] Store feature provenance and parameters in `dataset.yaml`.
- [x] Generate a visual audit PDF with raw signal and envelope.

## 4. Model Path

- [x] Add a dataset path that returns multi-channel tensors and target metadata.
- [x] Pass `in_channels` into the TCN backbone.
- [x] Use FCOS-1D as the default head.
- [x] Mask classification loss for `unclear` while keeping localization/objectness.
- [ ] Keep YOLO as a smoke baseline only.

## 5. Runs

- [ ] Sanity run on `yolo_dataset_v3`, seed 42, 10 epochs, raw-only.
- [ ] Sanity run on `yolo_dataset_v3`, seed 42, 50 epochs, multimodal.
- [x] Hard C1 short and intermediate runs through the auxiliary/scale-aware variants.
- [ ] Hard C1 run, seed 42, 50 epochs, raw/bandpass only.
- [ ] Hard C1 run, seed 42, 50 epochs, full multimodal.
- [ ] Promote to seeds `42,123,7` only after the single-seed run beats baseline.
- [ ] Before a 50-epoch proof run, formalize a multi-seed selection rule or move to a class-balanced detection objective.

## 6. Evaluation

- [ ] Report known-class mAP for `2um`, `4um`, `10um`.
- [ ] Report class-agnostic event AP/recall including `unclear`.
- [ ] Report `unclear` localization recall separately.
- [ ] Report per-class AP, macro/micro F1, collar F1, and TIDE.
- [ ] Report background false-positive rate at the selected operating threshold.
- [ ] Report SNR-binned metrics if SNR metadata is available.
- [x] Aggregate short-run P2 JSONs into `summary.csv` and `leaderboard.md`.
- [x] Add threshold sweep diagnostics and validation-selected calibration under a background-FPR constraint.
- [x] Add calibrated per-class/error-type diagnostics and per-class threshold calibration.

## 7. Decision Gate

- [ ] If full multimodal does not improve known-class mAP by at least 0.05 absolute over raw-only, stop and inspect features/labels before scaling.
- [ ] If known-class mAP@0.5 is below 0.74 on hard C1, do not claim proof yet.
- [ ] If background FPR is above 5 percent at the operating threshold, add or rebalance hard negatives before changing architecture.
- [ ] If short-duration AP remains near zero, prioritize label-boundary and temporal-resolution fixes before model size changes.
