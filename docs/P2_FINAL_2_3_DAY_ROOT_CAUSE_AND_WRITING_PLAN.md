# P2 Final 2-3 Day Root-Cause and Writing Plan

> **Historical protocol notice (2026-07-13).** The content-identity audit
> supersedes every external-background and `n=730` claim in this executed plan.
> Use `P2_COMPLETE_STUDY_REPORT.md` and
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`
> for publication. The frozen-checkpoint root-cause work remains part of the
> valid audit history where the complete report retains it.

Date: 2026-07-11

Status: executed, then extended by the definitive writing-freeze recovery audit
on 2026-07-12. Gate A corrected the external-background evaluation and
Workstreams B-F established high low-score candidate availability. The final
validation-selected per-class/raw recovery showed that threshold suppression
alone does not rescue AP. See `docs/P2_WRITING_FREEZE.md`.

Authority: this plan does not reopen P2 candidate selection. It authorizes a
bounded correctness/root-cause audit, inference-only diagnostics from frozen
checkpoints, paper synthesis, reproducibility verification, and documentation
cleanup. Any training is conditional on finding a concrete correctness defect
that invalidates the frozen result.

Primary evidence bundle:

`artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10`

Definitive current disposition:

`reject_no_eligible_candidate_at_gate2`

## 1. Executive Recommendation

Use the remaining two or three days to answer one final scientific question:

> Why does P2 retain reasonable class-agnostic event recall while collapsing
> one or more known classes under controlled background FPR?

Do not spend this time on another architecture, augmentation, loss, threshold,
or representation search. The highest-value outcome is a verified explanation
of the negative result and a complete writing handoff.

The work should proceed in this order:

1. verify that class collapse is not caused by class-ID, cache, checkpoint,
   threshold, or evaluator wiring errors;
2. decompose collapse into threshold suppression, no-overlap misses,
   localization misses, and class confusion;
3. inspect representative examples and score distributions;
4. freeze the root-cause conclusion;
5. write the Methods, Results, Discussion, and Limitations material directly
   from machine-readable evidence;
6. rerun all reproducibility and consistency checks;
7. stop P2 work.

## 2. Fixed Scientific State

The following results are frozen and must remain the primary study result:

| Variant | Mean mAP | 95% half-width | Mean recall | Stress FPR max | Wilson95 max |
|---|---:|---:|---:|---:|---:|
| `plain` | 0.302 | 0.237 | 0.601 | 0.052 | 0.071 |
| `scale_only` | 0.259 | 0.120 | 0.568 | 0.059 | 0.078 |
| `event_only` | 0.276 | 0.141 | 0.677 | 0.049 | 0.068 |
| `scale_event` | 0.262 | 0.091 | 0.678 | 0.047 | 0.064 |

Frozen interpretation:

- none of the four candidates passed Gate 2;
- every candidate collapsed for at least one known class and seed;
- every candidate passes the corrected external-background point-FPR and
  Wilson requirements;
- every paired objective-effect confidence interval spans zero;
- no auxiliary objective is retained;
- five-seed confirmation was not authorized;
- no P2-over-P1 improvement claim is supported;
- Hilbert+STFT does not justify its small gain and approximately 2 ms cost.

The new work may explain these findings. It may not silently replace them.

## 3. Objectives

### 3.1 Primary objective

Determine whether the universal class-collapse finding is:

1. a valid model/data limitation;
2. a threshold-calibration side effect;
3. a classification failure despite successful event detection;
4. a localization failure;
5. or a correctness defect in labels, class mapping, checkpoint reconstruction,
   prediction decoding, or metric computation.

### 3.2 Secondary objectives

- Produce paper-ready tables and figures that explain the failure mechanism.
- Distinguish aggregate model weakness from seed-specific instability.
- Explain the relationship between event recall and known-class AP.
- Establish whether FPR control is obtained by suppressing true events.
- Verify that the negative conclusion is reproducible from frozen artifacts.
- Consolidate the final P2 narrative into the cross-project manuscript context.

### 3.3 Operational objective

Finish with one immutable supplementary audit bundle containing:

- exact input artifact references and hashes;
- root-cause tables and figures;
- representative-example manifests;
- commands needed to regenerate the analysis;
- a decision document stating whether the rejection is confirmed or corrected;
- no ambiguous remaining P2 task list.

## 4. Non-Goals and Prohibited Work

The following work is prohibited unless a correctness defect invalidates the
existing evidence:

- new backbones;
- new input representations;
- new augmentation recipes;
- new loss weights or auxiliary objectives;
- DCR, event-gate, class-disambiguation, or FCOS range searches;
- per-class thresholds presented as the primary result;
- test-set threshold tuning;
- relaxation of the Wilson or class-collapse gates;
- selecting `event_only` because it narrowly misses the Wilson requirement;
- adding seeds to rescue a candidate that already failed an existing seed;
- 50- or 100-epoch training;
- choosing examples or thresholds to make one model look favorable;
- rewriting the original final bundle in place.

Diagnostic oracle analyses are allowed only if labelled clearly as diagnostic
upper bounds and written to a new artifact directory.

## 5. Core Research Questions

The audit must answer all of the following.

### 5.1 Data and class identity

- Are source class IDs exactly `0=2um`, `1=4um`, `2=10um`, `3=unclear`?
- Does the feature-cache manifest preserve those IDs for all 2,888 rows?
- Is `unclear` masked from known-class loss but retained for event targets?
- Are any known classes accidentally filtered by SNR, duration, width, or
  ambiguous-label policy?
- Are train, validation, and test class frequencies consistent with the
  registered dataset metadata?
- Do confusion matrices use the same class ordering as training and AP code?

### 5.2 Predictions before thresholding

- Does the detector emit any `2um`, `4um`, and `10um` predictions at low score?
- What is each class's score distribution on its own ground-truth events?
- Which incorrect class receives the highest score on collapsed-class events?
- Are collapsed predictions absent or merely below the selected threshold?
- Does event auxiliary product scoring disproportionately suppress one class?
- Does the class ranking change across seeds or objective variants?

### 5.3 Localization versus classification

- For each ground-truth event, is there a prediction with IoU >= 0.1?
- If so, does it reach IoU >= 0.5?
- If localization succeeds, is the predicted class correct?
- What fraction of errors are no-overlap, localization, class confusion, and
  below-threshold errors?
- Are `2um` failures concentrated in one duration or SNR range?
- Does class-agnostic event matching recover events whose known-class AP is
  zero?

### 5.4 Calibration and FPR

- What recall is lost when moving from score 0.01 to the frozen FPR 0.10
  threshold?
- Is the loss class-specific?
- Does the validation-selected threshold transfer similarly to standard and
  external backgrounds?
- Which background categories produce the Wilson failures?
- Is the Wilson failure driven by many marginal scores or a small number of
  high-confidence false positives?
- Would an oracle per-class threshold recover class AP only by violating the
  global FPR requirement?

### 5.5 Seed stability

- Are class score distributions qualitatively different across seeds?
- Does one class collapse in every seed or does the collapsed class vary?
- Are errors associated with checkpoint selection or whole-training dynamics?
- Do the validation histories show temporary class recovery followed by
  collapse, or persistent failure throughout training?

## 6. Hypotheses to Test

The audit should test hypotheses in the following order.

### H1 - Class mapping or evaluator mismatch

Prediction class indices, source labels, or confusion-table labels may use a
different ordering.

Why first: universal `2um` collapse across objectives can arise from one shared
mapping defect. This is the only finding that could invalidate the entire
conclusion without changing the model.

Evidence required:

- source YAML and cache class maps;
- ten sampled label rows per class traced source-to-cache-to-dataset tensor;
- synthetic metric fixture with one perfect prediction per class;
- checkpoint output class-axis inspection;
- confusion matrix class ordering.

### H2 - Threshold suppression

The detector may localize and classify minority events at low scores, but the
global FPR threshold may remove them.

Evidence required:

- per-class recall at thresholds 0.01, 0.05, 0.10, 0.20, frozen threshold, and
  an oracle class-specific threshold;
- score histograms for true positives, confused events, and backgrounds;
- threshold-versus-recall and threshold-versus-FPR curves;
- explicit statement that oracle thresholds are not final operating points.

### H3 - Classification failure with preserved event detection

Class-agnostic event recall may remain reasonable while class logits confuse
particle sizes.

Evidence required:

- event-matched confusion matrix independent of the final class label;
- event AP versus known-class AP by seed;
- class confusion counts among IoU >= 0.5 matches;
- margin between the correct class score and highest incorrect class score.

### H4 - Localization or temporal-scale failure

Collapsed classes may have systematically different widths, durations, or
signal morphology that prevent IoU >= 0.5.

Evidence required:

- IoU distribution by true class;
- AP/recall by duration bin and class;
- no-overlap versus localization-miss counts;
- center and width residual distributions;
- representative examples from short, medium, long, and very-long bins.

### H5 - Data imbalance or separability limit

The corrected dataset may not provide enough separable minority-class evidence
under the current representation and model.

Evidence required:

- class counts by split;
- training sampler exposure by class;
- feature or signal summary distributions by class;
- confusion concentration and score overlap;
- evidence that mapping, threshold, and localization defects were excluded.

### H6 - Event auxiliary score interaction

Product scoring may suppress correctly localized events in `event_only` and
`scale_event`.

Evidence required:

- inference-only comparison of frozen score mode versus raw class score;
- event-probability distributions by true class;
- quality/FPR change with score-mode override, clearly labelled diagnostic;
- comparison to `plain` and `scale_only`, which do not use product scoring.

This hypothesis cannot explain collapse in `plain`; it can only explain why the
event-auxiliary variants fail differently.

## 7. Workstream A - Correctness and Provenance Audit

### Goal

Eliminate implementation defects before interpreting the collapse as a model
limitation.

### Tasks

- [x] Revalidate the registered source dataset and corrected feature cache.
- [x] Verify the 2,888/2,888 semantic label match audit.
- [x] Emit class counts by source, cache, and loaded tensor for every split.
- [x] Trace a deterministic sample of at least ten known events per class.
- [x] Trace at least ten `unclear` events through masking and event-target code.
- [x] Verify class names and ordering in source YAML, cache metadata, dataset
  loader, model output, decoder, AP evaluator, and confusion writer.
- [x] Verify all twelve run manifests point to the canonical corrected cache.
- [x] Verify all checkpoint state dictionaries match reconstructed models.
- [x] Verify standard and stress reports use identical per-run thresholds.
- [x] Verify external backgrounds are appended only to test evaluation.
- [x] Add a perfect-prediction three-class evaluator regression test.
- [x] Add a deliberately permuted-class regression test that must fail.
- [x] Write `CLASS_IDENTITY_AUDIT.md` and `class_identity_audit.json`.

### Required output

The audit must provide a table like:

| Layer | 2um ID | 4um ID | 10um ID | unclear ID/policy | Status |
|---|---:|---:|---:|---|---|
| Registered source | 0 | 1 | 2 | 3 | pass/fail |
| Feature cache | 0 | 1 | 2 | 3 | pass/fail |
| Dataset loader | 0 | 1 | 2 | localization only | pass/fail |
| Detector output | 0 | 1 | 2 | no known-class logit | pass/fail |
| AP evaluator | 0 | 1 | 2 | excluded | pass/fail |
| Confusion report | 0 | 1 | 2 | separate event policy | pass/fail |

### Gate A

If all mappings and identities pass, proceed to failure decomposition.

If a mapping or evaluator defect is found:

1. freeze the original rejection bundle unchanged;
2. document the exact affected code and metrics;
3. add a regression test reproducing the defect;
4. repair the implementation;
5. regenerate evaluation for all twelve checkpoints;
6. compare original versus corrected results in a new bundle;
7. do not retrain unless training labels or targets were wrong.

## 8. Workstream B - Frozen-Checkpoint Failure Decomposition

### Goal

Explain every collapsed class using the existing twelve checkpoints.

### Implementation

Start with the existing `scripts/audit/analyze_p2_errors.py` CLI and extend it
only where it cannot produce the required decomposition. Add one reusable
analysis module and one grouped CLI only if existing artifacts cannot answer
the questions:

- reusable code: `p2/class_collapse_audit.py`;
- CLI: `scripts/audit/audit_p2_class_collapse.py`;
- tests: `tests/test_p2_class_collapse_audit.py`.

Do not modify training, calibration, decoding defaults, or final selection
logic.

### Required analysis levels

For every variant and seed, calculate:

1. ground-truth count by known class;
2. number of any-class predictions before final thresholding;
3. number of predictions for each class before final thresholding;
4. maximum correct-class score per ground-truth event;
5. maximum incorrect-class score per ground-truth event;
6. best any-class IoU per ground-truth event;
7. best correct-class IoU per ground-truth event;
8. status at the frozen threshold;
9. event-detection status independent of class;
10. error category.

### Mutually exclusive event error categories

Assign each known ground-truth event to exactly one category:

- `matched_correct_class_iou050`;
- `matched_wrong_class_iou050`;
- `localized_iou010_to_050`;
- `below_threshold_correct_candidate`;
- `below_threshold_wrong_class_candidate`;
- `no_overlap_prediction`;
- `no_prediction`.

The ordering and tie-breaking rules must be written and unit-tested.

### Threshold analysis

Use these fixed diagnostic thresholds:

- 0.01;
- 0.05;
- 0.10;
- 0.20;
- each run's frozen validation-selected FPR 0.10 threshold.

Optionally compute one oracle per-class threshold on validation data. It may be
used only to estimate diagnostic recoverability. Report its external-background
FPR and never present it as a corrected final result.

### Score-mode analysis

For `event_only` and `scale_event`, compare from the same checkpoint:

- frozen product scoring;
- class score without event multiplication;
- event score alone for class-agnostic detection.

These are inference-only mechanism checks. The frozen product result remains
the study result.

### Required output files

- `collapse_event_rows.csv`: one row per known ground-truth event;
- `collapse_summary_by_run.csv`;
- `collapse_summary_by_variant.csv`;
- `class_score_quantiles.csv`;
- `threshold_class_recall.csv`;
- `background_score_quantiles.csv`;
- `event_vs_class_detection.csv`;
- `CLASS_COLLAPSE_ROOT_CAUSE.md`;
- `class_collapse_root_cause.json`.

### Gate B

The workstream is complete only when every zero-AP cell has a dominant,
quantified failure mechanism and all row counts reconcile with source GT counts.

## 9. Workstream C - Representative Example Audit

### Goal

Connect aggregate metrics to inspectable signals without cherry-picking.

### Sampling policy

Select examples deterministically before viewing them:

- five correctly detected examples per known class, if available;
- five below-threshold misses per known class;
- five class confusions per known class;
- five localization failures per known class;
- five no-overlap/no-prediction events per known class;
- ten high-confidence external-background false positives;
- examples from each seed and objective variant where possible.

If a category contains fewer than the requested count, include every example.
Use a hash- or sorted-ID-based rule, not subjective visual selection.

### Required visualization

Each example should show:

- raw signal;
- ground-truth interval and class;
- predicted interval, class, and score;
- class-score vector;
- event score when available;
- IoU;
- frozen threshold;
- duration bin;
- source ID and split;
- error category.

### Required outputs

- `representative_examples_manifest.csv`;
- `representative_examples/` with deterministic PNG or PDF panels;
- `REPRESENTATIVE_FAILURES.md` summarizing recurring patterns;
- a short table of example-selection counts and any unavailable categories.

### Interpretation rules

- Examples illustrate quantified patterns; they do not establish frequency.
- Do not use visually compelling cases not selected by the deterministic rule.
- Keep source IDs so every panel is reproducible.
- Do not include sensitive or unregistered paths in paper figures.

## 10. Workstream D - Background and Wilson Failure Analysis

### Goal

Explain why point FPR can remain below 0.10 while the Wilson upper bound fails.

### Tasks

- [x] Report background sample count, FP count, point FPR, and Wilson interval
  for every run.
- [x] Break false positives down by external-background category/source.
- [x] Report maximum score and score quantiles by background category.
- [x] Identify whether failures come from many marginal detections or a few
  high-confidence detections.
- [x] Compare standard and external-background populations.
- [x] Verify that no external category leaks into training or validation.
- [x] Plot point FPR and Wilson interval for all twelve cells.
- [x] Correct the original omitted-row defect and explain why the corrected
  per-seed Wilson requirement passes without adding seeds.

### Required outputs

- `background_failures_by_run.csv`;
- `background_failures_by_category.csv`;
- `background_score_distribution.png`;
- `fpr_wilson_all_cells.png`;
- `BACKGROUND_FAILURE_ANALYSIS.md`.

## 11. Workstream E - Paper-Facing Synthesis

### Goal

Turn the frozen evidence and root-cause audit into manuscript-ready material.

### 11.1 Required final tables

1. Dataset and label-policy table.
2. P2 factorial configuration table.
3. Candidate quality, recall, FPR, Wilson, and uncertainty table.
4. Paired scale/event/interaction effect table.
5. Per-class AP and collapse-cell table.
6. Event-detection versus known-class detection table.
7. Error decomposition by variant and seed.
8. Standard versus external-background table.
9. Raw versus raw+Hilbert+STFT representation/latency table.
10. Rejected-hypothesis chronology covering augmentation, DCR,
    class-disambiguation, FCOS range, long-event recovery, and final objectives.

### 11.2 Required final figures

Reuse or regenerate only figures that answer a manuscript question:

1. candidate mAP with three-seed confidence intervals;
2. external FPR point estimates and Wilson upper bounds;
3. known-class AP by objective variant;
4. paired objective effects with confidence intervals;
5. event recall versus known-class mAP;
6. error-mechanism composition by class;
7. correct-class versus competing-class score distributions;
8. representative success/confusion/miss/background panels;
9. raw versus Hilbert+STFT quality-latency comparison.

### 11.3 Methods text

Write complete paragraphs for:

- corrected dual-clean source and 2,888-row provenance;
- three-known-class plus masked-`unclear` policy;
- raw-input feature cache and train-only augmentation;
- TCN+FCOS detector and parameter-scope distinction;
- 2x2 objective factorial;
- validation-only threshold selection;
- standard and external-background evaluation;
- Wilson interval rule;
- class-collapse rule;
- paired uncertainty calculation;
- preregistered Gate-2 stopping rule.

### 11.4 Results text

The Results section should state, in this order:

1. all twelve cells and audits completed;
2. no candidate was eligible;
3. `plain` had the highest mean mAP but unacceptable uncertainty and class/FPR
   failures;
4. event objectives increased mean event recall but not stable known-class
   quality;
5. all objective-effect intervals span zero;
6. all variants had known-class collapse;
7. all variants passed the corrected external-background Wilson bound;
8. five-seed confirmation was not authorized;
9. Hilbert+STFT did not justify its cost;
10. root-cause diagnostics explain the event-versus-classification gap.

### 11.5 Discussion text

Discuss:

- why event sensitivity is insufficient for particle-size classification;
- why controlled FPR changes the apparent ranking;
- how seed instability limits strong claims;
- why auxiliary objectives cannot be credited with a gain;
- what the representation ablation says and does not say;
- why the result is a pipeline study rather than CNN-versus-transformer proof;
- why the preregistered negative result is scientifically useful;
- which future work would require a new study rather than continuation.

### 11.6 Limitations text

State explicitly:

- only three factorial seeds were authorized before Gate 2;
- five-seed confirmation was skipped by rule, not by compute shortage;
- the global threshold couples FPR control and minority-class recall;
- confidence intervals are wide with three seeds;
- P2 and P1 are not architecture-controlled;
- the external-background set represents known recorded conditions, not every
  deployment environment;
- diagnostic oracle analyses are post-hoc explanations, not primary results.

## 12. Workstream F - Reproducibility and Repository Closure

### Goal

Ensure a writer or reviewer can reproduce every final statement without
training or searching the repository.

### New audit bundle

Write new outputs under:

`artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_<run-id>/`

The bundle must contain:

- `run.json`;
- references and hashes for the frozen factorial bundle;
- exact commands;
- source snapshot or revisions plus dirty-state evidence;
- all root-cause CSV/JSON/Markdown outputs;
- representative-example manifest and panels;
- final tables and figures;
- `ROOT_CAUSE_DECISION.md`;
- `REPRODUCE_ANALYSIS.md`;
- `artifact_inventory.sha256`;
- evidence audit report.

Do not copy or modify the frozen factorial checkpoints. Reference them by path
and checksum.

### Repository tasks

- [x] Add focused unit tests for every new analysis rule.
- [x] Run the full P2 suite.
- [x] Run the root workspace suite separately.
- [x] Run `workspace doctor`.
- [x] Validate the new artifact manifest.
- [x] Verify every checksum.
- [x] Run `git diff --check` in root and nested repositories.
- [x] Confirm no P2 jobs or interactive sessions remain.
- [x] Update `README.md`, `docs/EXPERIMENT_LOG.md`, and the dated root writing
  note only if the root-cause interpretation changes.
- [x] Create one paper-facing index linking every final table and figure.
- [x] Preserve historical failed attempts; do not delete evidence.

## 13. Decision Tree

### Outcome A - No correctness defect

This is the expected path.

Actions:

1. retain `reject_no_eligible_candidate_at_gate2` unchanged;
2. add the quantified root-cause mechanism as supporting analysis;
3. finish manuscript material;
4. freeze the supplementary audit bundle;
5. stop P2 work.

Likely final wording:

> The detector retained class-agnostic event sensitivity, but particle-size
> classification was unstable and collapsed for minority classes under the
> validation-selected global threshold. External-background uncertainty also
> exceeded the preregistered bound. Consequently, no objective variant was
> promoted.

### Outcome B - Evaluation or reporting defect

Examples:

- class names are permuted only in evaluation;
- confusion/AP code maps a class incorrectly;
- the wrong calibrated row is selected;
- checkpoint reconstruction changes output semantics.

Actions:

1. preserve the original final bundle;
2. write a defect report and regression test;
3. fix the evaluator;
4. regenerate all twelve runs' calibration and diagnostics from frozen
   checkpoints;
5. rerun the exact frozen Gate-2 selector;
6. create a versioned corrected bundle;
7. run five-seed confirmation only if the corrected selector produces an
   eligible candidate.

No retraining is allowed for an evaluation-only defect.

### Outcome C - Cache label or training-target defect

Examples:

- known class IDs are wrong in cached targets;
- `unclear` masking suppresses a known class;
- one class is omitted from sampling or loss.

Actions:

1. stop all interpretation of affected runs;
2. preserve and mark the original bundle invalid for quality claims;
3. repair and fully audit the cache/target path;
4. rebuild only the corrected registered cache;
5. rerun the exact four-cell, three-seed factorial with no hyperparameter
   changes if time and compute permit;
6. otherwise document the study as invalidated rather than report a model
   rejection;
7. do not run a smaller favorable subset.

### Outcome D - No defect, but a diagnostic oracle improves results

Examples:

- per-class validation thresholds recover AP;
- disabling event-product scoring recovers one class;
- a lower threshold recovers recall while violating FPR.

Actions:

1. keep the primary rejection unchanged;
2. report the oracle as mechanism/future-work evidence;
3. quantify its FPR and instability costs;
4. do not promote it or launch confirmation;
5. define any follow-up as a new preregistered study.

## 14. Two-Day Schedule

### Day 1 morning - Identity and evaluator correctness

- Run source/cache/loader class identity checks.
- Add perfect and permuted prediction regression tests.
- Verify threshold parity and checkpoint reconstruction.
- Produce `CLASS_IDENTITY_AUDIT.md`.
- Apply Gate A by midday.

### Day 1 afternoon - Failure decomposition

- Implement or extend the collapse audit.
- Run all twelve frozen checkpoints.
- Generate event-level rows, score quantiles, and threshold diagnostics.
- Reconcile counts against existing confusion/TIDE outputs.
- Start deterministic representative-example rendering.

### Day 2 morning - Root-cause decision

- Complete representative examples and background-category analysis.
- Identify the dominant mechanism for every collapsed cell.
- Write `CLASS_COLLAPSE_ROOT_CAUSE.md` and `ROOT_CAUSE_DECISION.md`.
- Apply the final decision tree.

### Day 2 afternoon - Writing and freeze

- Generate final paper tables and figures.
- Draft Methods, Results, Discussion, and Limitations paragraphs.
- Create the paper-facing evidence index.
- Run tests, artifact validation, checksums, and workspace health checks.
- Freeze the supplementary bundle and stop P2 work.

## 15. Three-Day Schedule

Use the third day for quality, not additional model search.

### Day 1 - Correctness and mechanism

- Complete Workstreams A and the first half of B.
- Resolve all class identity and evaluator questions.

### Day 2 - Full diagnostics and examples

- Complete Workstreams B, C, and D.
- Run the analysis across all twelve checkpoints.
- Freeze the root-cause decision before manuscript editing.

### Day 3 - Manuscript and independent verification

- Complete Workstreams E and F.
- Have one person independently check every number against JSON/CSV evidence.
- Regenerate figures from a clean analysis directory.
- Verify all links, captions, units, seeds, and threshold descriptions.
- Perform a hostile review: list every sentence that could overstate P2.
- Finalize the writing handoff and close the repository task list.

## 16. Compute Plan

### CPU work

Use CPU for:

- source/cache identity checks;
- CSV/JSON aggregation;
- existing diagnostic parsing;
- manuscript tables and plots;
- checksum and artifact validation;
- unit tests.

### GPU work

GPU is justified only for frozen-checkpoint inference needed to recover
prediction-level scores or render diagnostics not already stored.

Expected bounded GPU work:

| Work | Checkpoints | Training | Estimate |
|---|---:|---:|---:|
| Low-threshold prediction collection | 12 | none | under 1 hour |
| Score-mode diagnostic overrides | 6 event-aux cells | none | under 30 minutes |
| Representative-example prediction materialization | reused predictions | none | minutes |
| Correctness rerun after evaluator-only fix | 12 | none | under 1 hour |

Do not reserve GPU time merely because it is available.

### Conditional retraining budget

Retraining is allowed only for a proven training-target/cache correctness
defect. If authorized, rerun the entire affected 12-cell protocol. Do not spend
the remaining time on a partial candidate screen.

## 17. Priorities

### Must complete

- class identity and evaluator audit;
- all-cell failure decomposition;
- background/Wilson explanation;
- root-cause decision;
- final manuscript tables and core figures;
- reproducibility bundle and completion checks.

### Should complete

- deterministic representative examples;
- score-mode mechanism analysis;
- event-versus-classification score plots;
- rejected-hypothesis chronology;
- independent number/caption review.

### Could complete

- additional duration/SNR stratification if metadata is reliable;
- supplementary interactive notebooks, provided canonical CSV/JSON outputs
  remain the source of truth;
- a small future-work protocol for class-aware calibration as a new study.

### Explicitly not worth doing

- another seed for a failed candidate;
- another objective weight;
- another representation;
- another long-event fix;
- another threshold chosen after viewing test results;
- broad repository refactoring unrelated to the analysis.

## 18. Paper-Facing Interpretation Templates

### If correctness passes and threshold suppression dominates

> P2 localized a substantial fraction of events, but the global operating
> threshold required for background control disproportionately suppressed
> minority-class detections. Lower or class-specific thresholds recovered
> sensitivity only as a diagnostic and did not satisfy the frozen robust-FPR
> rule.

### If correctness passes and class confusion dominates

> Class-agnostic event sensitivity did not translate into stable particle-size
> classification. Most localized minority-class events were assigned to a
> competing known class, indicating a separability or supervision limitation
> rather than a pure localization failure.

### If correctness passes and localization dominates

> The principal limitation was temporal localization for minority-class events:
> candidate predictions often overlapped events but did not reach IoU 0.5.
> This explains the gap between event sensitivity and known-class AP without
> supporting promotion under the frozen protocol.

### If an evaluator defect is found

> A post-freeze correctness audit identified an evaluator defect affecting
> class-specific metrics. The original bundle is retained for traceability, and
> all twelve frozen checkpoints were reevaluated under the repaired evaluator
> before applying the unchanged selection rule.

### If no single mechanism dominates

> P2 failure was multi-factorial: class confusion, threshold suppression,
> localization errors, and seed instability varied across classes and runs.
> No objective variant consistently addressed these failures while preserving
> external-background control.

## 19. Risks and Mitigations

### Risk: turning diagnostics into post-hoc model selection

Mitigation: freeze the current rejection, label every oracle analysis, and
forbid candidate promotion without rerunning the unchanged selector after a
correctness repair.

### Risk: spending the remaining time rebuilding existing reports

Mitigation: reuse existing confusion, TIDE, duration, calibration, and final
factorial outputs. Implement only missing event-level decomposition.

### Risk: cherry-picked examples

Mitigation: predeclare deterministic example sampling and publish the manifest.

### Risk: ambiguous class policy

Mitigation: include the complete three-known-class plus masked-`unclear`
contract in every methods and audit document.

### Risk: invalid conclusions from tiny class counts

Mitigation: report denominators, per-seed values, and uncertainty; do not rely
only on percentages.

### Risk: a correctness defect is found too late for full retraining

Mitigation: perform identity/evaluator checks first. If training evidence is
invalid and a full rerun cannot finish, report invalidation rather than a
partial favorable rerun.

### Risk: root-cause work delays manuscript writing

Mitigation: start Methods and frozen Results text in parallel once Gate A
passes. Root-cause details can enter Discussion and supplementary material.

## 20. Completion Criteria

This two- or three-day package is complete only when:

- [x] source, cache, loader, model, decoder, and evaluator class identities are
  verified;
- [x] perfect and permuted class-mapping tests pass;
- [x] every frozen zero-AP cell has a quantified dominant failure mechanism;
- [x] event detection and known-class classification are explicitly separated;
- [x] threshold suppression is quantified from fixed diagnostic thresholds;
- [x] background false positives are broken down by source/category;
- [x] representative examples follow a deterministic manifest;
- [x] the root-cause decision states whether the original rejection is
  confirmed, corrected, or invalidated;
- [x] no diagnostic oracle is presented as primary evidence;
- [x] all required paper tables and figures exist;
- [x] Methods, Results, Discussion, and Limitations drafts are complete;
- [x] a supplementary immutable audit bundle is frozen;
- [x] all tests, workspace checks, artifact validation, and checksums pass;
- [x] no P2 process remains running;
- [x] active documentation contains one consistent conclusion;
- [x] no further P2 task remains under the current study objective.

## 21. Final Stop Rule

At the end of this package, stop P2 experimentation.

If no correctness defect is found, the Gate-2 rejection remains definitive and
the root-cause analysis becomes its explanation.

If an evaluation-only defect is found, reevaluate all frozen checkpoints and
reapply the unchanged gate.

If a training-target defect is found but the complete corrected factorial
cannot be rerun, mark the P2 result invalidated rather than substituting a
partial experiment.

Any new model, loss, thresholding strategy, representation, or calibration
method requires a separate study objective and preregistration after the paper
writing phase.
