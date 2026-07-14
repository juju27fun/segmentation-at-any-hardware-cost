# P2 Gate-A Correctness Audit and Corrected Conclusion

> **Superseded correction (2026-07-13).** Gate A fixed path loading but did not
> test content identity. All 305 purported external rows overlap the cache noise
> pool, so every external-background and `n=730` conclusion below is withdrawn.
> The authoritative replacement is `P2_COMPLETE_STUDY_REPORT.md` backed by
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`.

Date: 2026-07-12

Status: complete. This record supersedes the external-background portions of
the 2026-07-11 frozen decision; it does not alter the frozen bundle in place.

## Defect

The original standard and external-stress calibration reports were numerically
identical. The stress report recorded the 305-row manifest path but silently
skipped every external row when its historical `P0/...` paths were unresolved
in the final local workspace. Both reports therefore contained only 425
standard no-event test samples instead of 730 samples.

The defect invalidates the original external-background FPR and Wilson claims.
It does not affect training, validation threshold selection, known-class AP,
event recall, objective effects, or class-collapse diagnostics.

## Repair

- External manifest loading now fails if any selected row is unresolved.
- Historical `P0/data/processed/Noise/...` paths resolve through the registered
  `datasets/processed/noise/v1` dataset when necessary.
- Duplicate resolved paths fail validation.
- Perfect and deliberately permuted three-class evaluator fixtures lock the
  class order.
- The twelve frozen checkpoints were re-evaluated without training in a new
  artifact bundle.

## Audit Results

- Full feature cache: 5,247/5,247 rows passed.
- Source/cache semantic labels: 2,888/2,888 matched.
- Deterministic traces: ten events for each of `2um`, `4um`, `10um`, and
  `unclear`; all 40 passed source-to-cache-to-loaded-target checks.
- `unclear` is loaded as class ID `-1`, class weight `0`, with its event
  interval retained.
- Run/checkpoint matrix: 12/12 strict state-dictionary reconstructions passed.
- Detector class axis: exactly `2um`, `4um`, `10um` for every checkpoint.
- Standard/stress threshold identity: 36/36 rows passed.
- External manifest: 305/305 test-only background rows resolved.
- Corrected stress denominator: 730 no-event samples for every run.
- Frozen bundle inventory hash remained unchanged during remote correction.
- Corrected artifact inventory validates completely.

## Corrected Gate-2 Result

| Variant | Mean mAP | Mean recall | Stress FPR max | Wilson95 max | Eligible |
|---|---:|---:|---:|---:|---:|
| `plain` | 0.302 | 0.601 | 0.052 | 0.071 | no |
| `scale_only` | 0.259 | 0.568 | 0.059 | 0.078 | no |
| `event_only` | 0.276 | 0.677 | 0.049 | 0.068 | no |
| `scale_event` | 0.262 | 0.678 | 0.047 | 0.064 | no |

Every variant now passes the point-FPR and Wilson upper-bound requirements for
all three seeds. Every variant remains ineligible because at least one known
class collapses in at least one seed. All paired objective-effect confidence
intervals still span zero.

The definitive disposition remains:

`reject_no_eligible_candidate_at_gate2`

The corrected selector reports `plain` and `event_only` as a bounded
descriptive fallback pair. Neither is eligible, so the preregistered five-seed
confirmation remains unauthorized. No training was performed or is required
for this evaluation-only defect.

## Evidence

Corrected artifact root:

`artifacts/segmentation-at-any-hardware-cost/p2_gate_a_corrected_external_background_20260712`

Primary files:

- `gate_a_audit/class_identity_audit.json`
- `gate_a_audit/CLASS_IDENTITY_AUDIT.md`
- `cache_audit/feature_cache_audit.json`
- `calibrated_thresholds_gate_a_corrected_stress.json`
- `corrected_selection/final_objective_selection.json`
- `artifact_inventory.sha256`

Slurm job: `23479414`, completed in 4 minutes 31 seconds.

## Gate A Decision

The class mapping, cache labels, loaded targets, checkpoint reconstruction,
decoder/evaluator class axis, and threshold transfer are correct. The
external-background reporting defect is repaired and all affected evaluations
are regenerated. Proceed to Workstream B using the corrected Gate-2 state.
