# P2 Finalization Execution Log

> **Historical execution notice (2026-07-13).** The content-identity audit
> supersedes every external-background and `n=730` claim below, including the
> 2026-07-12 Gate-A repair. Use `P2_COMPLETE_STUDY_REPORT.md` and
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`
> for publication; this file remains the chronological audit trail.

Started: 2026-07-11

Plan: `docs/P2_FINALIZATION_PLAN.md`

This is the chronological audit trail for the final P2 study closure. Record
correctness failures, infrastructure failures, rejected evidence, successful
gates, job identifiers, decisions, and deviations from the plan here.

## 2026-07-12 - Gate-A External-Background Correction

- Found that original standard and stress calibration outputs were numerically
  identical except for the recorded manifest path.
- Root cause: 305 unresolved external paths were silently skipped, leaving the
  stress denominator at 425 instead of 730.
- Added fail-closed path resolution and registered-noise fallback coverage.
- Added perfect and permuted three-class evaluator regression fixtures.
- Full cache re-audit passed 5,247/5,247 files and 2,888/2,888 source labels.
- All twelve frozen checkpoints reconstructed with strict state loading.
- Slurm job `23479414` regenerated stress inference without training.
- Corrected FPR maxima are 0.047-0.059; Wilson maxima are 0.064-0.078. Every
  variant passes the corrected external-background gate.
- Every variant remains ineligible due to known-class collapse. Five-seed
  confirmation remains unauthorized.
- New evidence bundle:
  `p2_gate_a_corrected_external_background_20260712`.
- The original frozen bundle was not modified. Its external-background claims
  are superseded; its quality, objective-effect, and collapse evidence remains
  valid.

## 2026-07-12 - Workstreams B-F and Final Stop

- Added an exhaustive event/background decomposition with seven exclusive
  categories and fixed threshold 0.01/0.05/0.10/0.20 analyses.
- Initial job `23479688` was cancelled after review found missing prediction
  intervals needed for panels; its partial directory was preserved and is not
  evidence.
- Corrected job `23479689` completed all twelve frozen checkpoints in 5m52s:
  4,596 event rows and 8,760 background rows reconciled exactly.
- All 15 frozen zero-AP cells are dominated by correctly classified,
  IoU-qualified candidates below the global operating threshold.
- Threshold suppression accounts for 1,418/1,696 failures (83.6%).
- Independent per-GT correct-class candidate coverage drops from 0.9569 at
  diagnostic threshold 0.01 to 0.6310 at frozen thresholds; `2um` is most
  affected. This quantity is not metric-equivalent recall.
- Event-product scoring diagnostically suppresses 304 additional correct
  matches but is not the shared cause because `plain` and `scale_only` also
  collapse.
- Corrected background analysis confirms 425 standard plus 305 external rows
  per run and Wilson upper bounds below 0.10 in every cell.
- Generated 64 deterministic panels, ten paper tables, ten paper figures, and
  four manuscript sections.
- Historical supplementary audit passed 16/16 packaging checks. Its
  threshold-only interpretation and reproduction path are superseded by the
  writing-freeze entry below. Historical bundle:
  `artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_20260712`.
- Stop decision: P2 is closed. Any additional calibration, data, model, or
  representation experiment is a new study.

## 2026-07-12 - Writing-Freeze Recovery and Final Closure

- Materialized and verified the exact canonical cache locally after the first
  recovery launch exposed a workspace-migration portability gap.
- Validation-selected per-class product thresholds rescued no checkpoint;
  every variant retained class collapse and `2um` mean AP was 0.000-0.002.
- Raw class scoring rescued neither event-objective variant and `2um` mean AP
  remained 0.000.
- This supersedes the threshold-only causal interpretation: low-score candidate
  availability is high, but class-score ranking/calibration is not sufficiently
  separable or stable under metric matching and FPR control.
- The canonical writing-freeze bundle passed 24/24 scientific checks,
  checksums, artifact validation, and contains a reconstructable source archive.

## 2026-07-11 - Goal Initialization

- Created a persistent execution goal covering implementation, training,
  collection, criticism, iteration, documentation, and final evidence freeze.
- Froze the primary operating point at background FPR 0.10.
- Froze the mandatory new experiment as the corrected raw-input 2x2 objective
  factorial.
- Froze confirmation to exactly the selected candidate and one comparator with
  five total seeds.

## 2026-07-11 - Phase 0 Audit

### Local state

- Nested P2 repository was clean before finalization files were added.
- Workspace root contained concurrent user-owned changes, primarily for a P1
  MOMENT research path. They were preserved.
- `workspace doctor` passed before finalization implementation.
- Baseline P2 suite passed: 79 tests in 1.45 seconds.

### Remote state

- Jupyter runner was idle.
- pfcalcul migration could not proceed because the queue was not empty:
  - job `23479379`, P1 MOMENT, running;
  - job `23479380`, P1 MOMENT evaluation, pending on dependency.
- Decision: do not migrate, synchronize, or submit P2 work while this unrelated
  chain remains active. Continue local implementation and verification.

### Evidence reconciliation

- Corrected dual-clean channel confirmation was already collected locally.
- Corrected cache audit status: pass.
- Corrected source semantic label match: 2,888/2,888.
- Corrected `scale_event` raw runs for seeds 7, 42, and 123 passed the new final
  protocol audit.
- The collected legacy raw objective factorial used
  `particles2snr_f_c1_4class_lim10_trainval`, not the canonical dual-clean
  source. It remains diagnostic evidence but is rejected for corrected final
  selection.

## 2026-07-11 - Final Execution Path Implementation

### Added

- `p2/finalization.py`:
  - final run-tag parsing;
  - corrected protocol auditing;
  - matrix completeness/uniqueness checks;
  - Wilson upper confidence bounds;
  - standard/stress calibration normalization;
  - frozen eligibility and simplicity-aware selection.
- `scripts/summarization/summarize_p2_finalization.py`:
  - protocol audit CLI;
  - selection JSON and Markdown;
  - top-level `run.json` generation.
- `scripts/experiments/run_p2_final_objective_factorial.sh`:
  - installed-package execution without `PYTHONPATH`;
  - corrected root resolution;
  - retained-run protocol audit;
  - nine missing corrected factorial trainings;
  - standard and external-stress calibration;
  - automatic preregistered selection.
- `scripts/experiments/run_p2_final_confirmation.sh`:
  - reads the frozen factorial result;
  - copies exactly two candidates;
  - adds only seeds 11 and 99;
  - regenerates five-seed standard/stress evidence.
- A30 Slurm wrappers for factorial and confirmation under
  `orchestration/pfcalcul/slurm/`.
- Focused finalization tests.

### Failed attempt

- The first focused-test command invoked `chmod` from the workspace root with
  nested-project-relative paths. It failed before tests or training ran.
- Cause: command working directory and path convention did not match.
- Correction: use workspace-relative
  `segmentation-at-any-hardware-cost/...` paths from the workspace root.
- Impact: no generated evidence or source file was corrupted.

- A combined invocation containing one workspace-root test and the complete
  nested P2 suite failed during collection with `ModuleNotFoundError: scripts`.
- Cause: selecting a root test changed pytest's root/configuration context, so
  the nested repository's CLI package was not on its project test path.
- Correction: run workspace-root tests and the P2 suite as separate commands,
  as required by the independent-repository contract.
- Impact: no test body, training, or artifact generation ran in the failed
  invocation. The separated suites passed.

### Successful verification

- Real retained corrected `scale_event` audit: pass for seeds 7, 42, 123.
- Focused finalization/threshold/cache tests: 17 passed.
- Full P2 suite after factorial implementation: 85 passed in 1.41 seconds.
- Shell syntax and Python compilation checks passed for the factorial path.
- Root Slurm contract test: 1 passed.
- Complete workspace-root test suite: 81 passed.
- Full P2 suite after confirmation implementation: 85 passed in 1.40 seconds.
- `workspace doctor`: passed.

## Pending

- Complete and collect the corrected objective factorial.
- Apply the frozen selection rule.
- Complete and collect five-seed confirmation.
- Run and collect frozen-finalist diagnostics at FPR 0.10.
- Complete diagnostics, latency synthesis, evidence freeze, and definitive
  conclusion.

## 2026-07-11 - Documentation Consolidation Started

- Linked the finalization plan and execution log from `README.md`.
- Marked the augmentation roadmap and old FPR 0.05 evidence gate historical.
- Marked the detection pipeline plan as implemented methodology rather than an
  active experiment queue.
- Retained augmentation negative results and the FCOS assignment audit as
  explicit rejected-path evidence.
- Marked the old task checklist and pre-finalization experiment verdict as
  historical.
- Deferred final metrics, selected configuration, and definitive verdict until
  the corrected factorial and five-seed confirmation are frozen.

## 2026-07-11 - Remote Migration and Synchronization Audit

### Migration finding

- The workspace current-state document was stale: the remote guarded migration
  had already completed at `2026-07-11T11:00:56+02:00`.
- Final workspace: `/home/jleboulch/Internship_jlb_2026_workspace`.
- Legacy workspace remains retained and is still used by the active P1 MOMENT
  Slurm chain.
- No migration command was rerun.

### Final-workspace verification

- Remote `workspace doctor`: passed.
- Installed imports `p2`, `detseg`, and `p0` resolve from the reorganized final
  workspace without path injection.
- Corrected dual-clean cache: present.
- Corrected channel-confirmation checkpoints: present.
- External background-stress manifest: present.
- Finalization source was synchronized only into the final workspace, not the
  active legacy tree.
- Checksum-mode rsync dry run reported no source differences after sync.
- Real retained corrected `scale_event` protocol audit passed remotely for
  seeds 7, 42, and 123.

### Failed remote test attempt

- Overlapping root/P2 pytest checks on the pfcalcul login node did not complete
  promptly and left four CPU-active pytest processes.
- Cause: login-node execution was not an appropriate environment for these
  imported test suites, despite their short local runtime. Parallel launch
  amplified the problem.
- Correction: terminated exactly the four processes started by this audit.
  Future remote tests run inside the bounded Slurm factorial preflight.
- Impact: no training or evidence artifact was produced. Local root and P2
  suites remain green; remote compute-node verification is pending.

## 2026-07-11 - Corrected Objective Factorial Submitted

- Slurm job: `23479391`.
- Job name: `p2-final-obj`.
- Execution workspace:
  `/home/jleboulch/Internship_jlb_2026_workspace`.
- Requested resource: one A30 MIG, four CPUs, 24 GiB RAM, eight-hour limit.
- Expected matrix: corrected dual-clean raw input, seeds 7/42/123, four
  objective cells, with three protocol-audited `scale_event` runs reused and
  nine new trainings.
- The job performs CUDA, cache, full P2 test, retained-run protocol, complete
  matrix, standard calibration, external-stress calibration, and frozen
  selection gates before reporting success.
- Compute-node preflights passed:
  - CUDA ready on an NVIDIA A30 MIG;
  - cache verification passed for 5,247 files;
  - full P2 suite passed, 85 tests in 6.75 seconds;
  - retained corrected `scale_event` protocol audit passed.
- First new training started: `plain`, seed 7.

## 2026-07-11 - Confirmation Dependency Submitted

- Slurm job: `23479392`.
- Job name: `p2-final-conf`.
- Dependency: `afterok:23479391`.
- The confirmation cannot start unless the factorial, both calibrations, and
  frozen selection complete successfully.
- At runtime it reads `selected_variant` and `comparator_variant` from the
  factorial selection artifact and adds only seeds 11 and 99 for those two
  variants.

## 2026-07-11 - Final Diagnostic Path Prepared

- Found a correctness issue in historical diagnostics: when a calibration JSON
  contains FPR 0.01, 0.05, and 0.10 rows, diagnostics selected the first row
  matching the run tag, which is normally FPR 0.01.
- Added explicit `--calibrated-target-fpr` filtering and a regression test.
- Added frozen-finalist diagnostic aggregation for:
  - per-class AP;
  - known class/localization/missed counts;
  - event missed counts;
  - very-long mAP;
  - dominant failure categories.
- Added an inference-only final diagnostics launcher and A30 Slurm wrapper. It
  reads the final two variants and evaluates all five seeds at FPR 0.10; it
  performs no training or candidate selection.
- Full local P2 suite after these changes: 87 passed in 1.36 seconds.
- Added 95% t-interval half-widths to seed aggregates and paired scale/event/
  interaction effects with per-seed direction checks. Eligibility and candidate
  selection rules were not changed.
- Final diagnostics Slurm job: `23479401` (`p2-final-diag`).
- Dependency: `afterok:23479392`.
- The job is inference-only and cannot run unless both training stages pass.

## 2026-07-11 - Completion Auditor Added

- Added `scripts/audit/audit_p2_final_evidence.py` to prevent completion from
  being inferred only from successful Slurm jobs.
- The auditor requires:
  - a complete 12-cell factorial and five paired effects;
  - two distinct finalists and ten five-seed run/checkpoint cells;
  - standard and stress calibration;
  - complete diagnostics with no missing cell or class collapse;
  - corrected 2,888/2,888 provenance;
  - final JSON/Markdown decision;
  - artifact SHA-256 inventory.
- Complete/incomplete fixture tests pass.

## 2026-07-11 - Correctness-Gated Factorial Restart

### Rejected first submission

- Cancelled factorial `23479391` after 12 minutes 53 seconds.
- Cancelled dependent confirmation `23479392` and diagnostics `23479401`
  before they started.
- No new factorial run JSON or checkpoint had completed; only the three audited
  retained `scale_event` cells were present.
- Reason: the submitted selection path enforced FPR/Wilson/quality/simplicity
  but did not yet enforce the preregistered no-class-collapse eligibility gate.
- This was a correctness failure in the finalization harness, not a model
  result. No partial performance was inspected or used for tuning.

### Correction

- Factorial and confirmation now run explicit FPR 0.10 diagnostics before
  selection.
- Diagnostic completeness and mean per-class AP collapse are eligibility gates.
- Added regression coverage proving a high-mAP class-collapsed candidate is
  rejected.
- Focused corrected gate tests: 15 passed.

### Resubmission

- Corrected factorial job: `23479402`.
- Corrected confirmation job: `23479403`.
- Confirmation dependency: `afterok:23479402`.
- Compute-node corrected preflight passed 90 P2 tests and confirmed the
  diagnostic-aware launcher source.

### Predeclared no-eligible fallback

- Before any corrected result completed, defined the written-plan fallback for
  the case where every otherwise valid candidate has mean per-class AP collapse.
- Such a matrix receives status `bounded`, not `pass`.
- The simplest stable candidate and strongest comparator still receive the
  required five-seed confirmation so the study can reach a definitive bounded
  rejection/limitation rather than deadlock or start rescue tuning.
- FPR, Wilson, missing-data, or provenance failures do not qualify for this
  fallback.

## 2026-07-11 - Final Decision and Freeze Contracts

- Added a deterministic final-decision builder covering accepted and bounded
  outcomes. A bounded class-collapse result now states that no strong positive
  P2 claim is retained; it cannot reuse the positive acceptance wording.
- Corrected the completion audit so diagnostic disposition is conditional:
  accepted candidates require no class collapse, while a bounded conclusion
  requires observed collapse and the explicit
  `bounded_reference_reject_strong_claim` disposition.
- Added exact selected-graph latency aggregation from raw online timing samples.
  The freeze stage benchmarks all five selected checkpoints on A30 with the
  existing batch-1, optimized-feature, top-k 200 protocol.
- Added `run_p2_final_freeze.sh` and an A30 Slurm wrapper. The stage performs no
  training: it benchmarks latency, copies factorial evidence, builds the final
  decision, runs the completion audit, validates the artifact manifest, and
  writes the final SHA-256 inventory.
- Focused accepted/bounded decision and evidence tests: 5 passed.
- Full local P2 suite: 94 passed in 1.38 seconds.
- Root Slurm/latency contract tests: 13 passed.
- Pre-confirmation audit found that finalist selection still unconditionally
  computed four-cell factorial effects. A confirmation directory intentionally
  contains only two variants, so this would have failed after training with a
  missing-variant lookup. Selection now derives its candidate set from observed
  calibrated/diagnostic variants and computes paired factorial effects only for
  a complete four-variant matrix. A two-finalist/five-seed regression test was
  added; the full local P2 suite now passes 95 tests.

### Failed selective sync

- A selective `rsync` omitted relative-path preservation and created seven
  duplicate files at the two remote workspace roots.
- Detected the flattening before any downstream use, re-synced the same files
  with relative paths, and removed only the seven duplicates created by that
  command.
- Verified the intended nested/root paths exist and the accidental paths do
  not. Training artifacts and running-job sources were not modified.

### Remote freeze inputs and submission

- Remote preflight found that migration had omitted the locally collected
  corrected paper summary and 2,888-row cache-provenance audit. Their canonical
  local copies were synchronized to the same artifact paths in the migrated
  workspace and verified present; no evidence was regenerated or edited.
- Submitted analysis-only freeze job `23479404` with dependency
  `afterok:23479403`. It cannot run until both corrected training stages and
  their selection gates succeed.
- A path-contract dry run then found that integrated confirmation writes its
  diagnostics aggregate at the final run root, while the immutable bundle and
  decision builder consume `final_analysis/`. The freeze launcher now copies
  the root aggregate and Markdown report into `final_analysis/` before building
  the decision. This was corrected before job `23479404` could start.
- Reconciled the collapse implementation with the written no-catastrophic-seed
  rule before any calibrated class diagnostics were generated. The earlier
  aggregate only failed when a multi-seed mean class AP was `<=0.01`, which
  could average away one failed seed. Collapse now means any expected seed has
  AP `<=0.01` for any known class; the summary records exact seed/class cells,
  minimum cell AP, and minimum mean class AP.
- Added protocol rejection for incomplete epoch history and non-finite scalar or
  per-epoch numeric evidence. The three retained cells and first completed new
  cell all pass the stricter audit. Invalid decoded values remain additionally
  guarded by calibration/diagnostic generation and JSON serialization.
- The P2 suite passes 97 tests after the two diagnostic/protocol regressions.
- Verified that the external stress manifest contains test rows only; the
  calibration script therefore selects on the unchanged validation split and
  appends the 305 external backgrounds only to test evaluation. Selection now
  explicitly requires `fpr_constrained` status in both reports and identical
  standard/stress thresholds per run, preventing accidental stress retuning.
- Audited historical experiment launchers after labeling them outside the
  active chain. Seven still injected `PYTHONPATH` despite the migrated editable
  package contract. Removed those injections and added a repository-wide
  launcher regression test; historical methods remain present but no longer
  depend on sibling source-path tricks.
- Strengthened source reproducibility for the uncommitted synchronized
  execution state. The freeze now archives exact P2 and installed `detseg`
  source, copies the exact latency benchmark, records root/P2 revisions and
  dirty status/diffs, and writes a dedicated source checksum inventory. The
  completion audit requires this snapshot.
- Repeated the known mixed-root pytest collection failure once while combining
  a nested evidence test and root Slurm test. Separate contract runs passed:
  P2 99 tests and root finalization wrapper 3 tests.

## 2026-07-11 - Factorial Calibration Migration Failure

- All nine new trainings completed and the 12-cell protocol audit initially
  passed.
- Standard calibration then failed before producing a report because the three
  copied retained run manifests still contained the deleted legacy runtime path
  `P2/data/p2_c1_multimodal_dual_clean_jupyter_gain_composition_strong_v1`.
- Checkpoints and run evidence are intact. No calibrated metric or selection
  was produced, and no performance-driven change is being made.
- Repair: normalize only copied retained manifests to the registered
  `datasets/interim/...` cache while preserving `dataset_original`; require the
  canonical runtime cache in protocol audit; rerun the factorial launcher in
  reuse-only mode before calibration.
- First reuse submission `23479405` was cancelled during preflight, together
  with blocked dependents `23479406`/`23479407`, after review found the retained
  source audit still preceded copy normalization. No training or analysis had
  started. The audit now targets normalized copies in the final factorial run
  directory; a static ordering regression test was added.
- Corrected reuse chain: factorial `23479408`, confirmation `23479409`, freeze
  `23479410`.

## 2026-07-11 - Original Gate-2 Rejection

The external-background values in this historical entry are superseded by the
2026-07-12 Gate-A correction at the top of this log.

- Reuse job `23479408` completed the standard/stress calibrations and all 12
  FPR 0.10 diagnostics, then exited with the intentional no-selection code.
- No candidate was eligible:
  - `plain`: mAP `0.302 +/- 0.237`, recall `0.601`, stress FPR max `0.089`,
    Wilson max `0.120`;
  - `scale_only`: mAP `0.259 +/- 0.120`, recall `0.568`, stress FPR max
    `0.101`, Wilson max `0.134`;
  - `event_only`: mAP `0.276 +/- 0.141`, recall `0.677`, stress FPR max
    `0.078`, Wilson max `0.107`;
  - `scale_event`: mAP `0.262 +/- 0.091`, recall `0.678`, stress FPR max
    `0.080`, Wilson max `0.110`.
- Every variant had at least one seed/known-class AP `<=0.01` and at least one
  seed whose external-background Wilson upper bound exceeded `0.10`.
  `scale_only` also failed point FPR on seed 123.
- All five paired objective-effect confidence intervals span zero. No auxiliary
  objective is retained.
- Cancelled blocked confirmation/freeze jobs `23479409`/`23479410`. Five-seed
  confirmation was not authorized; launching it would relax Gate 2 post hoc.
- Added and tested a first-class factorial-rejection freeze path. Jobs
  `23479411` and enriched-report rerun `23479412` completed successfully.
- Final evidence audit: 16/16 checks pass. Workspace artifact validation and
  the complete SHA-256 inventory pass locally after collection.
- Immutable local bundle:
  `artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10`.
- Paper-facing outputs include candidate failure, objective-effect, and class
  collapse tables plus four targeted figures.

## 2026-07-11 - Completion Audit

- P2 suite: 102 passed.
- Root workspace suite: 97 passed.
- `workspace doctor`: healthy.
- Final artifact manifest: valid.
- Final evidence audit: pass, 0 failures.
- Local SHA-256 inventory: every entry verified.
- Root and nested `git diff --check`: pass.
- P2 pfcalcul queue: empty.
- Final outcome: no candidate promoted; P2 study closed at Gate 2 with no
  further training authorized under this study objective.
