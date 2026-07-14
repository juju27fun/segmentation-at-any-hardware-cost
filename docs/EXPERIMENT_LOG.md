# P2 Experiment Log

> **Historical log notice (2026-07-13).** The content-identity audit supersedes
> every external-background and `n=730` claim below. Use
> `P2_COMPLETE_STUDY_REPORT.md` and
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`
> for publication; this file is retained only as the experiment chronology.

Status: finalized. The corrected objective factorial produced no eligible
candidate due to class collapse, so the preregistered five-seed confirmation
was not authorized. Gate A later repaired the external-background evaluation;
all corrected cells pass the FPR/Wilson requirement.
The writing-freeze recovery audit shows that low-score candidates are abundant,
but validation-selected per-class thresholds and raw scoring do not rescue AP.
P2 experimentation is closed because class-score ranking and calibration are
not sufficiently separable or stable under the required FPR control.
The immutable decision is in
`../artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10/final_analysis/FINAL_DECISION.md`.

## Reference Dataset

Corrected final source:
`datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1`.

Registered labels: `2um`, `4um`, `10um`, `unclear`. The first three are the
known physical classes scored in mAP; `unclear` is an event/localization target
masked from known-class classification.

Reference split counts: train `1848`, val `462`, test `578`.

Final pfcalcul cache:
`datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1`.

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

## Final Verdict

Disposition: `reject_no_eligible_candidate_at_gate2`.

| Variant | Mean mAP | 95% half-width | Mean recall | Stress FPR max | Wilson95 max |
|---|---:|---:|---:|---:|---:|
| plain | 0.302 | 0.237 | 0.601 | 0.052 | 0.071 |
| scale_only | 0.259 | 0.120 | 0.568 | 0.059 | 0.078 |
| event_only | 0.276 | 0.141 | 0.677 | 0.049 | 0.068 |
| scale_event | 0.262 | 0.091 | 0.678 | 0.047 | 0.064 |

Every variant collapsed to effectively zero AP for at least one known
class/seed. Every variant passes the corrected external-background point-FPR
and Wilson bounds. No auxiliary objective is retained, no rescue tuning was
launched, and no P2-over-P1 improvement is claimed. See
`P2_GATE_A_CORRECTNESS_AUDIT.md`.

The earlier corrected representation comparison remains descriptive: adding
Hilbert+STFT changed mean mAP by `+0.0038`, recall by `+0.0133`, and online
latency by about `+2.0 ms`; this does not justify the added representation cost.

## Final Root-Cause Audit - 2026-07-12

- Frozen inference job `23479689` completed all twelve checkpoints without
  training.
- Reconciled 4,596 known-class event rows and 8,760 background rows.
- All 15 zero-AP run/class cells are dominated by
  `below_threshold_correct_candidate`.
- This category accounts for 1,418/1,696 failures (83.6%).
- Independent per-GT correct-class candidate coverage is 0.9569 at diagnostic
  threshold 0.01 and 0.6310 at the frozen operating thresholds; it is not
  metric-equivalent recall.
- Event-product scoring suppresses 304 additional correct matches in
  event-objective cells, but collapse also occurs without product scoring.
- Corrected external FPR/Wilson passes in all twelve runs; false positives are
  concentrated in nominally unlabeled standard particle-source files rather
  than external noise.
- Generated 64 deterministic representative panels, ten paper tables, ten
  figures, and complete Methods/Results/Discussion/Limitations drafts.
- Historical supplementary evidence audit: 16/16 packaging checks passed. The
  definitive writing-freeze audit below supersedes it with 24/24 checks.
- Final disposition remains `reject_no_eligible_candidate_at_gate2`; no P2
  candidate is retained and no further P2 experiment is authorized.

## Writing-Freeze Recovery - 2026-07-12

- Synchronized the exact immutable 3.9 GB cache into the registered local
  interim path; metadata hashes matched and 5,247 files passed verification.
- Validation-selected per-class product thresholds rescued 0/12 checkpoints.
- Raw class scoring rescued 0/6 event-objective checkpoints.
- Mean `2um` AP remained at 0.000-0.002 across all diagnostic policies.
- Canonical writing bundle passed 24/24 checks, artifact validation, and
  checksum verification:
  `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_20260712`.
