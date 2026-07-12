# P2 FCOS Long-Event Assignment Audit

Date: 2026-07-10

Status: completed rejected-hypothesis record. Do not launch further FCOS range
or long-event assignment searches during finalization; follow
`docs/P2_FINALIZATION_PLAN.md`.

## Question

Can fixed-FPR missed very-long events be explained by FCOS assigning no, too
few, or poor-quality positive locations to their ground-truth intervals?

## Method

The assignment audit reproduces the FCOS-1D training geometry: locations must
fall inside an interval and within their level's regression range; if several
intervals are candidates, the shortest interval wins. It reports candidate and
assigned positive counts, assignment retention, positives displaced by overlap,
and the retained locations' center-quality ratio `min(l, r) / max(l, r)`.

The range screen used the hard-C1 gain+composition reference cache and three
seeds (`7`, `42`, `123`). Every result below is evaluated after validation-set
threshold calibration to the gate target, background FPR <= 0.05.

## Assignment Findings

Historical full-cache audit (`7,885` events) found zero ground-truth intervals
with zero candidate positives or zero assigned positives for either of these
range configurations:

| Configuration | FCOS regression ranges |
|---|---|
| Reference | `(0, 1024), (1024, 2048), (2048, inf)` |
| Range screen | `(0, 1024), (1024, 1536), (1536, inf)` |

The follow-up test-split overlap audit contains `895` events, including `225`
very-long events:

| Configuration | Very-long assigned p05/p50 | Retention p05/p50 | Displaced positives p50 | Center quality p05/p50 |
|---|---:|---:|---:|---:|
| Reference | 126 / 128 | 1.000 / 1.000 | 0 | 0.389 / 0.441 |
| Range `32,48` | 94 / 96 | 1.000 / 1.000 | 0 | 0.409 / 0.465 |

Interpretation: very-long intervals are not starved of locations, and the
shortest-interval tie-break is not stealing their candidate positives. Changing
the range moves positives between levels, but does not repair a coverage or
overlap failure. The existing FCOS loss already gives localization more weight
to central positives through its centerness target.

## Calibrated Range Screen

| Candidate | mAP@0.5 | Recall | Test FPR | Missed events | Very-long mAP@0.5 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Reference | 0.321 | 0.609 | 0.040 | 350.3 | 0.033 | Reference |
| Range `32,48` | 0.352 | 0.544 | 0.036 | 408.3 | 0.029 | Rejected: recall, missed events, and very-long mAP regress |
| Range `32,48` + long bbox loss 1.5 | 0.355 | 0.542 | 0.030 | 410.3 | 0.024 | Rejected: same regressions; strong seed instability |

The long-bbox weighted variant also produced a recall range of `0.323` to
`0.689` across the three seeds. It is not a defensible candidate despite its
mean mAP.

## Scientific Conclusion

The FCOS missing-positive, regression-range, and overlap-displacement
hypotheses are rejected for the current hard-C1 configuration. More
long-event-specific assignment variants are not justified by the observed
geometry and would be post-hoc hyperparameter searching.

This does not prove that P2 cannot improve. It narrows the remaining likely
causes to representation/class discrimination, localization quality despite
adequate supervision, and seed instability. The current controlled-FPR
candidate (`w005_class_none`) is blocked primarily by class errors and a large
seed gap, so the next detector work should target class-disambiguation
stability rather than another FCOS range change.

## Reproducibility

- Audit implementation: `segmentation-at-any-hardware-cost/scripts/audit/inspect_p2_long_event_handling.py`.
- Test-split audit outputs on pfcalcul:
  `artifacts/segmentation-at-any-hardware-cost/p2_jupyter_rtxpro_range_m32_48_longbbox_screen/assignment_audits/overlap_quality_reference_test/`
  and `assignment_audits/overlap_quality_range_m32_48_test/`.
- Calibrated screen summary:
  `artifacts/segmentation-at-any-hardware-cost/p2_jupyter_rtxpro_range_m32_48_longbbox_screen/augmentation_calibration_summary.md`.
