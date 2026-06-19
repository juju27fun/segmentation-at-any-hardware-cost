# P2 Experiment Log

## Current Local Outputs

- `P2/data/p2_c1_multimodal_v0`
  full C1 multimodal cache, 3193 rows, 12 channels, audit status `pass`.
- `P2/results/p2_v0_short_compare`
  sixteen comparison runs on the full cache:
  raw-only 2 epochs, full 12-channel multimodal 2 epochs, full 12-channel with
  background sampler weight 5 for 2 epochs, full 12-channel with background
  sampler weight 2 for 5 epochs, and full 12-channel with the event/no-event
  auxiliary head for 2, 5, and 10 epochs, including targeted class-weight,
  event-class auxiliary, ordinal auxiliary, and dense scale-aware FCOS variants,
  including two seeds for the strong, soft, and 10um-targeted dense scale-aware
  setups.

Fixed-threshold result summary, evaluated at score threshold 0.3:

| Run | Known mAP@0.5 | Event AP@0.5 | Background FPR |
|---|---:|---:|---:|
| raw, 2 epochs | 0.248 | 0.660 | 0.968 |
| full 12ch, 2 epochs | 0.224 | 0.677 | 0.809 |
| full 12ch, bg weight 5, 2 epochs | 0.190 | 0.558 | 0.682 |
| full 12ch, bg weight 2, 5 epochs | 0.332 | 0.655 | 0.962 |
| full 12ch, aux event/no-event, bg weight 2, 2 epochs | 0.145 | 0.633 | 0.223 |
| full 12ch, aux event/no-event, bg weight 2, 5 epochs | 0.450 | 0.614 | 0.096 |
| full 12ch, aux event/no-event, bg weight 2, 10 epochs | 0.461 | 0.728 | 0.223 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 42 | 0.508 | 0.587 | 0.070 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 42 | 0.479 | 0.663 | 0.134 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 42 | 0.570 | 0.663 | 0.166 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 123 | 0.440 | 0.702 | 0.185 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 123 | 0.436 | 0.673 | 0.204 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 123 | 0.490 | 0.649 | 0.178 |
| full 12ch, aux event/no-event, bg weight 2, class weights, 5 epochs | 0.487 | 0.688 | 0.115 |
| full 12ch, aux event/no-event + event-class aux, bg weight 2, 5 epochs | 0.320 | 0.583 | 0.146 |
| full 12ch, aux event/no-event + ordinal aux, bg weight 2, 5 epochs | 0.449 | 0.708 | 0.191 |

Fine-grid validation-selected operating points with target background FPR <= 0.05:

| Run | Threshold | Test mAP@0.5 | Test Event AP | Test Recall | Test FPR |
|---|---:|---:|---:|---:|---:|
| raw, 2 epochs | 0.48 | 0.072 | 0.344 | 0.370 | 0.045 |
| full 12ch, 2 epochs | 0.50 | 0.146 | 0.502 | 0.554 | 0.064 |
| full 12ch, bg weight 5, 2 epochs | 0.43 | 0.094 | 0.366 | 0.432 | 0.032 |
| full 12ch, bg weight 2, 5 epochs | 0.60 | 0.041 | 0.258 | 0.264 | 0.000 |
| full 12ch, aux event/no-event, bg weight 2, 2 epochs | 0.40 | 0.127 | 0.492 | 0.562 | 0.038 |
| full 12ch, aux event/no-event, bg weight 2, 5 epochs | 0.38 | 0.421 | 0.559 | 0.674 | 0.045 |
| full 12ch, aux event/no-event, bg weight 2, 10 epochs | 0.50 | 0.381 | 0.631 | 0.691 | 0.025 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 42 | 0.45 | 0.456 | 0.532 | 0.625 | 0.038 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 42 | 0.43 | 0.382 | 0.575 | 0.650 | 0.038 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 42 | 0.54 | 0.377 | 0.432 | 0.479 | 0.006 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 123 | 0.54 | 0.211 | 0.461 | 0.487 | 0.013 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 123 | 0.41 | 0.258 | 0.561 | 0.611 | 0.013 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 123 | 0.58 | 0.248 | 0.462 | 0.522 | 0.038 |
| full 12ch, aux event/no-event, bg weight 2, class weights, 5 epochs | 0.43 | 0.383 | 0.599 | 0.658 | 0.045 |
| full 12ch, aux event/no-event + event-class aux, bg weight 2, 5 epochs | 0.38 | 0.156 | 0.410 | 0.427 | 0.006 |
| full 12ch, aux event/no-event + ordinal aux, bg weight 2, 5 epochs | 0.54 | 0.237 | 0.495 | 0.536 | 0.019 |

Per-class validation-selected thresholds on selected scale-aware checkpoints:

| Run | Thr 2um | Thr 4um | Thr 10um | Test mAP@0.5 | Test FPR | AP 2um | AP 4um | AP 10um |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full 12ch, aux event/no-event, bg weight 2, 5 epochs | 0.38 | 0.30 | 0.30 | 0.424 | 0.045 | 0.134 | 0.672 | 0.465 |
| full 12ch, aux event/no-event, bg weight 2, 10 epochs | 0.46 | 0.42 | 0.58 | 0.391 | 0.032 | 0.336 | 0.735 | 0.100 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 42 | 0.38 | 0.36 | 0.30 | 0.501 | 0.057 | 0.254 | 0.768 | 0.480 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 42 | 0.41 | 0.30 | 0.41 | 0.434 | 0.057 | 0.319 | 0.570 | 0.414 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 42 | 0.48 | 0.36 | 0.30 | 0.509 | 0.032 | 0.275 | 0.760 | 0.493 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50, bg weight 2, 5 epochs, seed 123 | 0.50 | 0.45 | 0.45 | 0.329 | 0.045 | 0.183 | 0.561 | 0.241 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.05/0.25, bg weight 2, 5 epochs, seed 123 | 0.40 | 0.30 | 0.30 | 0.385 | 0.025 | 0.235 | 0.543 | 0.377 |
| full 12ch, aux event/no-event, dense scale-aware FCOS 0.10/0.50 cw 1,1,2, bg weight 2, 5 epochs, seed 123 | 0.46 | 0.62 | 0.54 | 0.359 | 0.051 | 0.312 | 0.651 | 0.113 |
| full 12ch, aux event/no-event, bg weight 2, class weights, 5 epochs | 0.46 | 0.30 | 0.30 | 0.412 | 0.038 | 0.228 | 0.652 | 0.355 |
| full 12ch, aux event/no-event + event-class aux, bg weight 2, 5 epochs | 0.34 | 0.34 | 0.30 | 0.284 | 0.038 | 0.114 | 0.506 | 0.233 |
| full 12ch, aux event/no-event + ordinal aux, bg weight 2, 5 epochs | 0.54 | 0.30 | 0.30 | 0.320 | 0.045 | 0.090 | 0.502 | 0.367 |

These are not final proof metrics. They show that the complete P2 path runs on
the full cache and that background false positives remain the next major issue.
The threshold sweep and validation-selected calibration show that stricter
thresholds can lower background FPR, but event recall drops too sharply. The
dense scale-aware FCOS regularizer is still the best seed-42 local candidate.
With a stricter validation FPR constraint it reaches test mAP@0.5 = 0.456 at
test background FPR = 0.038, improving the previous retained point (0.421 at
0.045). It also improves `2um` AP and keeps `10um` usable, unlike the 10-epoch
run. However, the second-seed validation does not reproduce that operating
point: seed 123 reaches only test mAP@0.5 = 0.211 at FPR = 0.013 with global
strict calibration, or 0.329 at FPR = 0.045 with per-class calibration. Its
error audit shows the failure is mainly scale instability: `4um` remains usable,
while `2um` recall is low and `10um` is mostly missed or confused. Therefore the
scale-aware regularizer is promising but not robust enough for a 50-epoch proof
run without either a better scale-stability variant or an explicit multi-seed
selection rule. A softer dense scale-aware variant (`lambda=0.05`,
`margin=0.25`) improves seed 123 under calibration, especially `10um` in the
per-class operating point (AP 0.377 vs 0.241), but it degrades the seed-42
strict operating point (mAP 0.382 vs 0.456). It is therefore useful evidence
that the margin is too aggressive for some seeds, not a new retained candidate.
A 10um-targeted dense scale-aware variant (`lambda=0.10`, `margin=0.50`,
class weights `1,1,2`) improves the fixed-threshold mAP on both seeds and gives
the best seed-42 per-class operating point so far (mAP 0.509 at FPR 0.032).
It still fails as a robust proof candidate: under strict global calibration,
seed 42 drops to mAP 0.377 at very low FPR, while seed 123 remains weak
(mAP 0.248) with `2um` nearly suppressed and `10um` still low. The next P2 step
should be a formal multi-seed selection rule or a more direct class-balanced
detection objective, not another single-seed proof run.
