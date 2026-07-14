# P2 Augmentation Negative Results

Date: 2026-07-07

Status: retained negative evidence. Its proposed detector follow-up was
subsequently audited in `docs/P2_FCOS_LONG_EVENT_ASSIGNMENT_AUDIT.md`; active
work is now limited by `docs/P2_FINALIZATION_PLAN.md`.

Historical data convention for the experiments in this note used the old
`particles2snr-f-dual-clean-c1-yolo-3class@v1` registration and its derived
caches. Final corrected evidence instead uses
`particles2snr-f-dual-clean-c1-yolo-4class@v1`, where `unclear` is registered
but masked from known-class classification. Do not mix metrics across these
registrations.
The augmentation results below are retained as historical negative evidence;
generated caches and checkpoints from non-reference datasets can be removed.

This note explains why the P2 augmentation program has not produced a gate-ready
candidate. The short version is:

> Augmentation was useful diagnostically, but no augmentation recipe is useful
> enough for promotion. The best candidate controlled background FPR only by
> losing too many real events, especially very-long events.

## Evidence Chain

The augmentation work passed plumbing and cache-quality checks:

- label transforms were deterministic and train-only;
- cache verification passed on augmented caches;
- invalid labels stayed at 0;
- nonfinite signals stayed at 0;
- visual audits were physically plausible at smoke scale.

Those checks only prove the augmentation implementation is safe enough to test.
They do not prove the resulting model is better.

## Stage 3 Screen

The first Stage 3 screen showed why the transforms looked tempting. Some
candidate combinations improved mAP, recall, missed-event count, and very-long
mAP. However, every improvement came with background FPR regression.

![Stage 3 FPR vs mAP](augmentation_postmortem_assets/stage3_fpr_vs_map.png)

| Candidate | Why It Failed |
|---|---|
| `gain_noise` | Lower mAP than baseline and seed-specific FPR failure. |
| `gain_duration_low` | Better mAP/recall, but background FPR exploded. |
| `gain_frequency_low` | High mAP/recall, but FPR remained far above target. |
| `gain_composition_strong` | Best balanced short-screen candidate, but still FPR-regressed. |
| `all_tracks` | Too broad; worsened the same FPR/hallucination problem. |

The important point: these candidates were not useless because they did nothing.
They were useless for promotion because their sensitivity gains were bought with
too many background detections.

## Fixed-FPR Calibration

At FPR <= 0.05, most of the apparent Stage 3 gains disappeared.
`gain_composition_strong` was the only short-screen candidate that still looked
promising at the gate operating point.

![Stage 3 fixed-FPR metrics](augmentation_postmortem_assets/stage3_fixed_fpr_metrics.png)

At FPR <= 0.05:

- baseline: mAP 0.384, recall 0.345, missed 114.0, very-long mAP 0.024;
- `gain_composition_strong`: mAP 0.614, recall 0.555, missed 77.5,
  very-long mAP 0.108;
- `gain_frequency_low`: failed because seed 123 collapsed and FPR exceeded the
  target.

This justified one evidence-gate attempt for `gain_composition_strong`, but not
acceptance.

## Evidence Gate

The full evidence gate rejected `gain_composition_strong`.

The historical standalone evidence-gate image was not retained. The numerical
gate outcomes below are the preserved evidence; do not cite a missing figure.

What passed:

- CUDA/source/cache/test preflights;
- hard-cache verification;
- calibrated background FPR <= 0.05.

What failed:

- hard-C1 mAP proof: 0.576 vs required >= 0.74;
- event recall proof: 0.751 vs required >= 0.85;
- full-minus-raw calibrated mAP delta: 0.034 vs required >= 0.05.

The dominant blocker was `missed_events`. The model controlled hallucinations,
but did so by missing too many real events. The worst bin remained `very_long`,
with mAP around 0.09-0.10.

## Recovery Screen

The follow-up screen tested the obvious fixes before another evidence gate:

- weaker event-aux score multiplication;
- no event-aux score multiplication;
- predicted-duration-bin threshold calibration;
- duration-aware sampling;
- conservative low-probability stretch augmentation.

None improved all required fixed-FPR metrics together.

![Recovery screen no winner](augmentation_postmortem_assets/recovery_screen_no_winner.png)

The reference in this screen was `gain_composition_reference_global`:

- mAP 0.436;
- recall 0.606;
- FPR 0.024;
- missed events 352.5;
- very-long mAP 0.053.

Best attempted improvements were only marginal and incomplete:

- duration-calibrated reference: mAP 0.439, recall 0.609, missed 349.5,
  very-long mAP 0.055;
- long-event sampling improved seed 42 but did not carry to seed 123;
- no-aux scoring had no feasible seed-123 threshold and exceeded FPR target;
- low-stretch augmentation regressed mAP, recall, missed events, and very-long
  mAP.

## Final Diagnosis

The failed attempts point to a detector/objective limitation, not an
augmentation coverage limitation.

| Attempt Type | Result | Diagnosis |
|---|---|---|
| More/broader augmentation | Increased FPR or unstable seeds. | More variation amplifies background hallucination. |
| Strong composition | Best short-screen candidate, rejected at full gate. | Helps sensitivity but not enough under proof thresholds. |
| Frequency/duration variants | High screen metrics, bad calibrated FPR. | Sensitivity gains do not survive operating-point control. |
| Weaker event-aux scoring | Did not beat reference at fixed FPR. | Score multiplication is not the only bottleneck. |
| Duration-bin thresholds | Tiny gains only. | Thresholding cannot recover events the detector did not localize. |
| Long-event sampling | Seed-specific improvement only. | Sampling alone does not fix long-event representation/assignment. |
| Mild long-event stretch | Regressed fixed-FPR metrics. | Current long augmentation is not the missing mechanism. |

## Historical Follow-up Considered

At the time of this postmortem, another augmentation evidence gate was not
recommended.

The proposed follow-up was to inspect and modify the detector path for
very-long events:

- FCOS positive assignment for long intervals;
- regression range coverage for long events;
- localization loss weighting for long intervals;
- decoding/NMS behavior on long predictions;
- an eventness objective that improves recall without suppressive score
  multiplication.

The proposed promotion rule was the same fixed-FPR rule:

- background FPR <= 0.05 for every seed;
- higher mAP@0.5;
- higher event recall;
- fewer missed events;
- higher very-long mAP;
- no seed-specific win.

## Source Artifacts

- Stage 3 summary: `results/p2_aug_stage3_screening/augmentation_stage3_summary.json`
- Fixed-FPR calibration: `results/p2_aug_stage3_screening/augmentation_calibration_summary.json`
- Evidence gate: `results/p2_evidence_gate_gain_composition_strong/evidence_gate_summary.json`
- Recovery screen: `results/p2_missed_long_recovery_screen/augmentation_calibration_summary.json`

These artifact paths may no longer exist after repository cleanup; this note is
the retained summary of the failed augmentation program.
