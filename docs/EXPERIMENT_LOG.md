# P2 Experiment Log

## Reference Dataset

Reference source: `datasets/processed/particles2snr-f-dual-clean-c1-yolo-3class/v1`.

Classes: `2um`, `4um`, `10um`.

Reference split counts: train `1848`, val `462`, test `578`.

Latest pfcalcul working cache:
`datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_jupyter_gain_composition_strong_v0`.

## What Was Tested

Baseline P2 detection:
- Raw signal and full 12-channel multimodal features.
- Background sampling.
- Event/no-event auxiliary head.
- Class weights, event-class auxiliary, ordinal auxiliary.
- Dense scale-aware FCOS variants.

Augmentation:
- Gain/drift, real-noise SNR, composition, duration, frequency, and combined
  variants.
- Augmentation improved sensitivity in places, but usually raised background
  false positives or failed fixed-FPR confirmation.

Long-event / decode diagnostics:
- FCOS range and long-box loss checks.
- Threshold, NMS, top-k, and post-decode sweeps.
- Result: no large decode/NMS unlock. Main remaining errors are class confusion,
  below-threshold detections, and seed instability.

Class-disambiguation confirmation:
- Candidate: `w005_class_none`.
- Remote run: `artifacts/segmentation-at-any-hardware-cost/p2_jupyter_rtxpro_w005_class_none_confirm`.
- Hardware: pfcalcul Jupyter RTX PRO.
- Seeds: `7`, `42`, `123`, `11`, `99`.

## Current Verdict

`w005_class_none` is the best current controlled-FPR P2 candidate, but it is not
gate-ready.

Confirmed metrics:
- mAP@0.5: `0.447`
- recall: `0.682`
- mean background FPR: `0.047`
- max seed background FPR: `0.048`
- very-long mAP: `0.052`

Blocking issues:
- seed gap: `0.172`
- class errors: `373.8`

## Next Step

Stabilize class disambiguation and seed variance while keeping every seed under
background FPR `0.05`.
