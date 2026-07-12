# P2 Evidence Gate

Date: 2026-06-30

Status: historical. Its FPR 0.05 and proof-threshold policy predates the
corrected dual-clean annotation comparison. Active final selection follows
`docs/P2_FINALIZATION_PLAN.md`, with FPR 0.10 as the primary paper-facing
operating point. Keep this document as the record of the earlier gate.

This gate decides whether P2 is ready for expensive proof training. It must be
completed before launching 50 or 100 epoch runs.

## Promotion Rule

A P2 candidate is promotable only if all of the following are true:

- P1 source dataset preflight passes in strict mode.
- P2 feature-cache verification passes for the sanity and hard-C1 caches.
- Sanity TCN+FCOS reaches known-class mAP@0.5 >= 0.85.
- On hard C1, calibrated background false-positive rate is <= 0.05.
- On hard C1, calibrated full-multimodal known-class mAP@0.5 beats the
  raw/bandpass baseline by at least 0.05 absolute.
- Seed 42 and seed 123 hard-C1 full-multimodal calibrated mAP@0.5 differ by
  no more than 0.10 absolute.

## Proof Rule

Do not call a P2 run a proof unless all of the following are true:

- Hard-C1 known-class mAP@0.5 >= 0.74.
- Class-agnostic event recall including `unclear` >= 0.85 at the selected
  operating threshold.
- Background false-positive rate <= 0.05 at the selected operating threshold.
- No split-leakage, label, metadata, or cache audit failure is accepted
  silently.

## Gate Matrix

Use existing P2 training and calibration code. Do not add a new objective until
this matrix fails in a way that points to objective instability rather than
cache or data-gate problems.

| Dataset | Channels | Seed | Epochs | Purpose |
|---|---|---:|---:|---|
| sanity v3 | raw-only | 42 | 10 | Check basic model/data plumbing. |
| sanity v3 | full multimodal | 42 | 10 | Check multimodal sanity ceiling. |
| hard C1 | raw-only | 42 | 10 | Establish same-run baseline. |
| hard C1 | full multimodal candidate | 42 | 10 | Check best current candidate. |
| hard C1 | full multimodal candidate | 123 | 10 | Check seed stability. |

The full multimodal candidate is the current documented family: full channels,
event/no-event auxiliary head, background sampler weight 2, dense scale-aware
FCOS with `lambda_scale_ord=0.10`, `scale_ord_margin=0.50`, and
`scale_ord_class_weights=1,1,2`.

## Decision

- If the sanity gate fails, debug cache generation and model wiring before more
  hard-C1 training.
- If hard-C1 full multimodal does not beat raw-only by the required margin,
  inspect feature distributions and labels before scaling.
- If the two hard-C1 seeds remain unstable, plan a class-balanced detection
  objective next instead of launching a 50 epoch proof run.
