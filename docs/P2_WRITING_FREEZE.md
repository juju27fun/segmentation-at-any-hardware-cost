# P2 Writing Freeze

> **Superseded freeze (2026-07-13).** This 2026-07-12 handoff is preserved for
> audit history, but all external-background and `n=730` claims are withdrawn.
> The no-candidate decision remains unchanged. Use `P2_COMPLETE_STUDY_REPORT.md`
> and `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`
> for every publication claim and table.

Date: 2026-07-12

Status: historical study closure; superseded for publication evidence.

## Decision

P2 is frozen with disposition `reject_no_eligible_candidate_at_gate2`. No
candidate is retained, no additional seed or training run is required, and the
study should proceed to writing. New model, representation, data, or calibration
research belongs to a separately preregistered study.

Canonical artifact:
`artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_20260712`

## Final Results

- All four factorial variants contain at least one seed/class AP cell at or
  below 0.01.
- Corrected evaluation uses 425 standard plus 305 external background samples
  per run. Every preregistered global-policy cell passes point FPR and Wilson95
  at 0.10.
- The low-score decomposition reconciles 4,596 known-class events and 8,760
  background rows across twelve frozen checkpoints.
- Independent per-GT correct-class candidate coverage is 0.9569 at score 0.01
  and 0.6310 at the frozen global operating point. For `2um`, it is 0.9014 and
  0.0000. These values are candidate coverage, not metric-equivalent recall.
- Validation-selected per-class product thresholds rescue zero of twelve
  checkpoints. Mean `2um` AP remains between 0.000 and 0.002 by variant.
- Raw class scoring rescues zero of six event-objective checkpoints and yields
  mean `2um` AP of 0.000. Direct raw-mode evaluation uses all 730 backgrounds
  per run; its FPR/Wilson result passes and matches the preliminary totals.
- The event head has descriptive sample-level AUROC of 0.876-0.927 across the
  six applicable runs, showing event/background information without solving
  localization-aware physical-class detection.

## Interpretation

Localized low-score candidates are commonly available, and the global
operating threshold removes many of them. However, threshold suppression alone
is not a sufficient causal explanation or remedy: validation-selected
class-specific thresholds and raw scoring do not recover known-class AP under
metric matching and background control. The defensible conclusion is that
class-score ranking and calibration are not sufficiently separable or stable,
especially for `2um`, under this dataset, representation, detector, and
three-seed protocol.

## Writing Inputs

- `ROOT_CAUSE_DECISION.md`: definitive disposition and interpretation.
- `final_analysis/WRITING_FREEZE_DECISION.md`: recovery-policy result.
- `paper/tables/`: twelve canonical manuscript tables.
- `paper/figures/`: ten canonical figures.
- `paper/manuscript/`: Methods, Results, Discussion, and Limitations drafts.
- `FINAL_EVIDENCE_AUDIT.md`: 24/24 closure checks.
- `REPRODUCE_ANALYSIS.md`: clean-directory regeneration procedure.
- `CLEAN_REGENERATION_AUDIT.md`: byte-identical independent regeneration proof.
- `FINAL_CRITICAL_REVIEW.md`: supported claims, unsupported claims, residual
  limitations, adversarial checks, and stop assessment.
- `provenance/p2_source_snapshot.tar.gz`: reconstructable source snapshot.

The earlier factorial, Gate-A, and class-collapse bundles remain immutable
inputs. Their external-background or threshold-only interpretations are
superseded where the writing-freeze artifact says so.
