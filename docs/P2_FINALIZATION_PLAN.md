# P2 Finalization Plan

> **Historical protocol notice (2026-07-13).** The content-identity audit
> supersedes every external-background and `n=730` claim in this record. Use
> `P2_COMPLETE_STUDY_REPORT.md` and
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`
> for publication. The plan remains useful only as the preregistered chronology.

Date: 2026-07-11

Final status: completed with disposition
`reject_no_eligible_candidate_at_gate2`. No candidate passed Gate 2, so Phase 3
five-seed confirmation and selected-candidate latency were not authorized. See
`docs/P2_FINALIZATION_EXECUTION_LOG.md` and the immutable final evidence bundle.

Status: completed preregistration record for the final P2 closure.

This document supersedes active "next step" guidance in the augmentation
roadmap, the original evidence gate, the long-event audit, and the historical
experiment log. Those documents remain useful as research history and negative
evidence, but they must not independently trigger new experiments.

## 1. Finalization Objective

Close P2 with the strongest defensible result that can be produced during the
final experimental weekend, while minimizing researcher degrees of freedom.

The weekend must answer four questions:

1. Does the corrected P2 pipeline improve the quality/latency tradeoff over the
   current corrected P1 strict-FPR baseline?
2. Do selected Hilbert/STFT channels add enough value over the raw signal to
   justify their feature-computation and implementation cost?
3. Are the scale-ordinal and event auxiliary objectives necessary, separately
   or together, for the corrected raw-input P2 result?
4. Which single P2 configuration should be frozen as the paper-facing default?

The weekend is not intended to maximize P2 mAP through another search. It is
intended to make the current result interpretable, reproducible, and ready to
write.

## 2. Final Scientific Scope

### 2.1 Claim in scope

P2 is a calibrated multimodal 1D detection pipeline based on TCN+FCOS. It may
improve detection quality under a controlled background false-positive rate,
at additional latency relative to the current P1 strict baseline.

The final claim is a pipeline comparison. It is not a transformer-versus-CNN
claim. P2 changes representation, augmentation, detector head, training
objectives, and calibration relative to several P1 candidates.

### 2.2 Claims out of scope

- Transformers are superior to CNNs for this task.
- P3/MOMENT improves full-trace detection.
- P2 is ready for embedded deployment.
- FPR 0.01 or 0.05 is robust across all seeds and background populations.
- A particular augmentation family independently causes the P2 gain.
- Very-long-event errors are solved.
- The previous mAP >= 0.74 proof threshold has been reached on the corrected
  annotation protocol.

### 2.3 Frozen dataset and label policy

- Canonical source: the registered dual-clean C1 four-label dataset used by the
  corrected P1 evaluator.
- Registered workspace source:
  `datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1`.
- Known classes: `2um`, `4um`, and `10um`.
- `unclear` remains a localization/event target and is masked from known-class
  classification loss.
- Reference particle count: 2,888 signals.
- Any final cache must verify 2,888/2,888 signal matches and 2,888/2,888
  semantic label matches against the canonical source.
- No legacy P2 annotation result may be mixed into corrected quality means,
  confidence intervals, or final candidate selection.

### 2.4 Frozen evaluation policy

- Primary operating point: target background FPR 0.10.
- Secondary diagnostic operating points: 0.05 and 0.01.
- Thresholds are selected on validation data only.
- Test data are used once for the predeclared final comparison.
- External-background stress evaluation is mandatory at the primary operating
  point.
- Report point FPR and Wilson 95% upper confidence bound.
- Primary quality metric: known-class mAP@0.5.
- Secondary metrics: class-agnostic event AP@0.5, event recall@0.5, per-class
  AP, seed gap, missed events, class confusion, and duration-binned AP.
- Deployment metrics: online batch-1 latency, feature time, model-forward time,
  decode time, total time, parameter count, and checkpoint size.

## 3. Existing Corrected Evidence

The following evidence is already complete and should be reused:

| Variant | Seeds | Epochs | Target FPR | mAP | Event AP | Recall | Test FPR | Online latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2 raw + current objectives | 3 | 10 | 0.10 | 0.262 | 0.554 | 0.678 | 0.073 | 14.924 ms |
| P2 raw+Hilbert+STFT + current objectives | 3 | 10 | 0.10 | 0.266 | 0.609 | 0.692 | 0.093 | 16.923 ms |
| P1 `swin1d+yolo` strict baseline | 3 | existing | 0.10 | 0.117 | 0.109 | 0.211 | 0.092 | 9.011 ms |

Both corrected P2 variants pass the external-background Wilson upper-95% rule
at target FPR 0.10. Lower target-FPR claims remain uncertain or fail for one or
more seeds.

The corrected feature comparison is already sufficient to show that the
selected Hilbert/STFT stack does not produce a large mAP gain over raw input.
It provides a small mean event-AP and recall gain at a latency cost of about
2 ms. It does not justify reopening the full 12-channel feature search.

The completed raw objective control on the legacy annotation protocol is useful
diagnostic evidence, but it is not sufficient for final causal attribution.
Its effects were seed-unstable and it must not be combined numerically with the
corrected comparison.

## 4. Mandatory Weekend Work

The mandatory work has five phases. Complete them in order. Do not launch the
next phase until the preceding gate passes.

## Phase 0 - Operational and Evidence Reconciliation

### Goal

Make the reorganized workspace the only active execution environment and
ensure that completed remote evidence is safely collected before new jobs.

### Tasks

- [ ] Query the live pfcalcul queue.
- [ ] Confirm Slurm and the Jupyter runner are idle.
- [ ] Collect outstanding legacy-tree results using the guarded collection
  scripts.
- [ ] Collect the completed legacy objective-control output for job `23477770`.
- [ ] Verify immutable collection manifests under
  `artifacts/cross-project/remote-pfcalcul/registry/`.
- [ ] Run the guarded pfcalcul migration finalizer only after the queue is
  confirmed empty.
- [ ] Confirm the final remote workspace is
  `$HOME/Internship_jlb_2026_workspace`.
- [ ] Update remote commands so they no longer target
  `$HOME/Internship_jlb_2026_src`.
- [ ] Run `workspace doctor` locally and remotely.
- [ ] Run the root and P2 test suites after migration.

### Required checks

From the workspace root:

```bash
orchestration/pfcalcul/scripts/pfcalcul_status.sh
orchestration/pfcalcul/scripts/pfcalcul_jupyter_runner_status.sh
.venv/bin/workspace doctor
.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests
```

Before any new GPU training, run the P2 GPU preflight in the target execution
environment:

```bash
.venv/bin/python segmentation-at-any-hardware-cost/scripts/audit/check_gpu_access.py \
  --require-cuda
```

### Gate 0

Proceed only if:

- the queue and Jupyter runner are idle before migration;
- outstanding artifacts are collected and manifested;
- the remote migration completes successfully;
- installed imports for `p2`, `detseg`, and `p0` work without `PYTHONPATH` or
  `sys.path` manipulation;
- `workspace doctor` passes;
- the P2 tests pass.

## Phase 1 - Minimal Execution-Path Repair

### Goal

Create one reliable final experiment path without refactoring the research
codebase.

### Known defects to repair

- Experiment scripts under `scripts/experiments/` currently resolve their root
  one directory too shallow.
- Several scripts export `PYTHONPATH`, contrary to the installed-package
  workspace contract.
- Root pfcalcul orchestration scripts still contain calls to deleted flat P2
  commands.
- Historical readiness outputs refer to old `P2/data`, `P2/results`, and flat
  command paths.
- Training emits per-run JSON files but the final evidence bundle also needs a
  canonical `run.json` manifest.

### Required implementation

- [ ] Add or repair one grouped finalization launcher under
  `scripts/experiments/`.
- [ ] Put reusable matrix/selection logic in `p2/` or an existing
  summarization module.
- [ ] Keep remote submission and synchronization in
  `orchestration/pfcalcul/`.
- [ ] Resolve the workspace root robustly from the grouped script location.
- [ ] Remove `PYTHONPATH` overrides from the final path.
- [ ] Invoke grouped commands such as
  `scripts/training/train_p2_detection.py` and
  `scripts/calibration/calibrate_p2_thresholds.py`.
- [ ] Write caches only under
  `datasets/interim/segmentation-at-any-hardware-cost/`.
- [ ] Write run evidence only under
  `artifacts/segmentation-at-any-hardware-cost/`.
- [ ] Add a valid top-level `run.json` to the final experiment output.
- [ ] Record the source dataset ID, cache audit hash, git revisions, command,
  environment, seeds, factor values, calibration grid, hardware, and timestamps.

### Verification

- [ ] Shell syntax check for the final launcher.
- [ ] CLI `--help` checks for every invoked grouped command.
- [ ] Focused unit tests for matrix generation and selection rules.
- [ ] Full P2 unit suite.
- [ ] Small cache smoke only if cache-building code changed.
- [ ] One seed, one epoch, bounded training smoke only if training invocation or
  model wiring changed.
- [ ] No performance conclusion from smoke output.

### Gate 1

Proceed only if the final launcher can produce a complete synthetic or bounded
smoke artifact with valid provenance and no old path references.

## Phase 2 - Corrected Raw Objective Factorial

### Scientific question

Are the scale-ordinal and event auxiliary objectives necessary for the
corrected raw-input P2 result?

### Fixed design

Use a 2x2 factorial on the corrected raw-input P2 configuration:

| Label | Scale ordinal | Event auxiliary | Event score mode |
|---|---:|---:|---|
| `plain` | 0.00 | 0.00 | none |
| `scale_only` | 0.10 | 0.00 | none |
| `event_only` | 0.00 | 0.50 | product |
| `scale_event` | 0.10 | 0.50 | product |

Fixed scale settings when enabled:

- margin: 0.50;
- class weights: `1,1,2`.

Other fixed settings:

- channels: raw signal only;
- backbone/head: TCN+FCOS;
- FCOS range multipliers: `32,48`;
- epochs: 10;
- seeds: `7,42,123`;
- parameter budget: unchanged from corrected confirmation;
- background sampling: unchanged;
- gain/composition augmented corrected cache: unchanged;
- augmentation seed and variants per source sample: unchanged;
- checkpoint selection rule: unchanged;
- threshold grid: identical for all four cells and frozen before training;
- validation, test, and external-stress samples: identical for all cells.

The existing corrected `scale_event` runs may be reused only after checking
that their complete protocol fingerprint matches the new matrix. If any factor,
cache hash, source revision, or evaluation setting differs, rerun that cell.

Expected new training count when reuse is valid: nine runs.

### Required outputs

- [ ] Twelve run manifests, including three validated reused runs if applicable.
- [ ] Checkpoints for every newly trained run.
- [ ] Validation calibration at FPR targets 0.01, 0.05, and 0.10.
- [ ] Standard-test diagnostics for every seed and target.
- [ ] External-background stress diagnostics at target FPR 0.10.
- [ ] Factorial summary by variant and seed.
- [ ] Paired effects for scale, event auxiliary, and their interaction.
- [ ] Mean, standard deviation, seed range, and paired confidence interval.
- [ ] Per-class AP and confusion tables.
- [ ] Event recall, missed-event count, and duration-binned AP.
- [ ] A machine-readable selection report.

### Predeclared primary decision rule

A candidate is eligible only if:

- all source/cache/label/provenance audits pass;
- validation-selected calibration is used without test retuning;
- each seed has external-stress point FPR <= 0.10;
- each seed has external-stress Wilson upper 95% bound <= 0.10;
- no known class collapses to effectively zero AP;
- no run has non-finite loss or invalid predictions.

Among eligible candidates:

1. Rank by mean known-class mAP@0.5.
2. Use event recall and event AP as secondary quality metrics.
3. Prefer the simpler candidate when the mean mAP difference is less than
   0.02 absolute and the mean recall difference is less than 0.03 absolute.
4. Prefer the candidate with the smaller seed gap when quality is otherwise
   tied.
5. Do not keep an auxiliary objective solely because one seed wins.

Complexity order from simplest to most complex:

1. `plain`;
2. `scale_only`;
3. `event_only`;
4. `scale_event`.

### Gate 2

The matrix is complete only when every expected cell is present and all
predeclared summaries can be generated without manual row editing. Do not add a
fifth candidate in response to the matrix results.

## Phase 3 - Five-Seed Confirmation

### Goal

Confirm the final selection and quantify seed uncertainty without starting a
new search.

### Candidates

Confirm exactly two configurations:

1. the candidate selected by Phase 2;
2. the simplest credible comparator, normally `plain`.

If `plain` wins Phase 2, use the strongest eligible non-plain candidate as the
comparator. Do not confirm more than two candidates.

### Protocol

- Reuse Phase 2 seeds `7,42,123`.
- Add seeds `11,99`.
- Keep 10 epochs and every other protocol field unchanged.
- Expected new training count: four runs.
- Recalibrate using all five validation runs under the same frozen method.
- Evaluate standard and external-stress backgrounds.
- Measure latency only for the selected final candidate unless model execution
  differs materially from an already measured configuration.

### Final selection rule

The selected candidate is accepted if:

- all five seeds satisfy external-stress point FPR <= 0.10;
- the candidate family satisfies the external-stress Wilson criterion;
- no seed suffers a catastrophic quality collapse;
- its mean quality advantage survives the five-seed aggregation; or
- it remains within the simplicity-equivalence margins and is simpler.

If no candidate satisfies every condition, select the simplest stable
configuration and weaken the claim. Do not launch a rescue search.

### Gate 3

After the five-seed report is generated, model selection is frozen. No more
training is allowed unless an audit reveals a correctness or provenance error.

## Phase 4 - Final Evaluation and Failure Analysis

### Required final tables

1. P1 versus final P2 quality/latency table at target FPR 0.10.
2. Raw versus raw+Hilbert+STFT corrected channel comparison.
3. Corrected objective factorial with paired effects.
4. Five-seed final-candidate uncertainty table.
5. Standard versus external-background FPR confidence table.
6. Per-class AP and confusion table.
7. Duration-bin and missed-event table.
8. Resource and latency breakdown.

### Required figures

- quality versus online latency;
- per-seed mAP and recall for the final two candidates;
- FPR point estimates with Wilson intervals;
- raw versus raw+Hilbert+STFT paired comparison;
- objective-factorial main effects;
- per-class AP or confusion summary;
- duration-binned AP or missed-event distribution.

Avoid generating redundant figures that do not answer a paper question.

### Required failure analysis

- Identify the dominant final TIDE/error categories.
- Report class confusion rather than only aggregate mAP.
- Report very-long-event performance without claiming it is solved.
- Separate below-threshold misses from localization failures.
- Check whether failures concentrate in one seed.
- Verify that FPR control is not achieved solely by suppressing event recall.
- Record examples for representative successes, misses, class confusions, and
  background false positives.

## Phase 5 - Evidence Freeze and Writing Handoff

### Final evidence bundle

Create one immutable final directory under:

`artifacts/segmentation-at-any-hardware-cost/p2_final_<run-id>/`

It must contain:

- `run.json`;
- `FINAL_DECISION.md`;
- `final_decision.json`;
- source/cache/provenance audits;
- complete run manifests;
- calibration JSON/CSV/Markdown outputs;
- standard and stress-background summaries;
- paired factorial summary;
- five-seed uncertainty summary;
- per-class and duration diagnostics;
- latency/resource reports;
- final tables and figures;
- checksums or an artifact inventory;
- exact git revisions for every consumed project;
- the exact registered dataset IDs;
- commands needed to regenerate summaries from existing predictions.

Large checkpoints may remain in their manifested run directories. The final
bundle should reference them by checksum and path rather than duplicate them.

### Final decision document

`FINAL_DECISION.md` must answer:

1. What is the selected P2 configuration?
2. Why was it selected under the predeclared rule?
3. What is its five-seed quality and uncertainty?
4. Does it satisfy external-background FPR 0.10?
5. How much slower is it than the P1 strict baseline?
6. Do Hilbert/STFT features justify their cost?
7. Which auxiliary objectives are retained and why?
8. What claims are supported?
9. What claims remain unsupported?
10. What are the dominant residual failure modes?

### Documentation consolidation

- [x] Update `README.md` with the final no-candidate disposition and evidence
  entrypoint.
- [x] Replace the current verdict in `docs/EXPERIMENT_LOG.md` with the corrected
  final verdict.
- [x] Mark `docs/P2_AUGMENTATION_ROADMAP.md` as historical/superseded.
- [x] Keep `docs/P2_AUGMENTATION_NEGATIVE_RESULTS.md` as negative evidence.
- [x] Mark the old FPR 0.05 evidence gate as historical.
- [x] Keep the FCOS long-event audit as a rejected-hypothesis record.
- [x] Reconcile all 3-class/4-class naming and explain the `unclear` policy.
- [x] Remove obsolete "next experiment" statements from active documents.
- [x] Link all paper-facing tables to the immutable final evidence bundle.

### Repository cleanup policy

Do not perform destructive cleanup before the evidence freeze.

After the freeze:

- keep reusable detection, feature, calibration, and diagnostic code active;
- label augmentation, DCR, class-disambiguation, recovery, and long-event
  launchers as historical where appropriate;
- keep cheap unit tests even for negative branches unless code is removed;
- remove historical branches from the default smoke workflow;
- quarantine uncertain generated material through the workspace quarantine
  mechanism;
- never delete datasets, checkpoints, or unsynchronized evidence without the
  required provenance audit and approved quarantine manifest.

## 5. Optional Escalation Rules

Optional work is allowed only after all mandatory phases are complete or when
a mandatory phase exposes a correctness issue.

### Allowed optional work

- Add two confirmation seeds as specified in Phase 3.
- Repeat a failed run caused by infrastructure, corruption, or preemption.
- Repair a correctness defect and rerun every affected matrix cell.
- Improve paper-facing plots or uncertainty summaries without retraining.
- Add an inference-only threshold analysis using already frozen validation and
  test predictions, provided it does not change the selected operating rule.

### Explicitly disallowed reopening

- new augmentation recipes;
- another DCR candidate;
- new FCOS ranges or long-box weighting;
- event-gate or class-disambiguation hyperparameter sweeps;
- new backbones;
- MOMENT/P3 detector expansion;
- 50- or 100-epoch proof runs;
- target-FPR-specific rescue tuning;
- selection based on the best test seed;
- an additional candidate after seeing the factorial results.

## 6. Why Training Remains at 10 Epochs

The corrected 10-epoch histories show substantial validation oscillation,
including occasional collapse and recovery. Training loss generally declines,
but validation mAP does not demonstrate a stable monotonic plateau.

Extending the same fixed-learning-rate protocol to 50 or 100 epochs would:

- increase best-checkpoint lottery effects;
- make comparisons more expensive without guaranteeing convergence;
- encourage post-hoc epoch selection;
- change the established comparison protocol;
- provide less scientific value than additional seeds.

The final weekend therefore prioritizes paired controls and five-seed
uncertainty. Optimization redesign belongs to future work unless a correctness
defect is found.

## 7. Resource and Time Budget

Expected bounded workload on an A30-class GPU:

| Work | New runs | Approximate GPU time | Mandatory |
|---|---:|---:|---|
| Objective factorial, with valid reuse | 9 | about 3 hours | yes |
| Five-seed confirmation | 4 | about 1.5 hours | yes |
| Bounded smoke | 1 short run | minutes | only if execution code changes |
| Calibration and diagnostics | inference only | under 1 hour | yes |
| Latency confirmation | selected candidate | minutes | if not already equivalent |

Allow additional wall time for queueing, collection, provenance verification,
summary generation, and rerunning infrastructure failures. Do not fill unused
GPU time with unplanned candidates.

## 8. Proposed Weekend Sequence

### Block A - Reconcile and preregister

- Complete Phase 0.
- Freeze this plan and the matrix specification before inspecting new test
  results.
- Collect the legacy objective-control evidence.
- Prepare the final run manifest and artifact directory.

### Block B - Repair and smoke

- Complete Phase 1.
- Run the full P2 unit suite.
- Run only the smallest applicable cache/training smoke.
- Submit the corrected factorial after the smoke gate passes.

### Block C - Analyze the factorial

- Collect all cells.
- Calibrate identically.
- Generate paired effects and eligibility checks automatically.
- Apply the predeclared selection rule.
- Submit exactly two five-seed confirmation candidates.

### Block D - Confirm and freeze

- Collect seeds 11 and 99.
- Generate the five-seed report.
- Select the final configuration.
- Set the experiment-freeze marker in the final decision manifest.

### Block E - Writing handoff

- Generate final tables and figures.
- Complete failure analysis.
- Consolidate documentation.
- Verify artifact links and checksums.
- Start the paper from the frozen claim and final evidence bundle.

## 9. Paper-Facing Interpretation Templates

### If `plain` is selected

The corrected raw-input TCN+FCOS detector provides the best simplicity-adjusted
quality/latency tradeoff. Auxiliary objectives did not produce a sufficiently
large or stable five-seed gain to justify their complexity.

### If `scale_only` is selected

Dense scale-ordinal supervision provides a reproducible corrected-protocol
benefit, while the event auxiliary objective is unnecessary. The final P2
pipeline retains scale supervision but removes event-score multiplication.

### If `event_only` is selected

Event auxiliary supervision improves event sensitivity under the selected FPR
0.10 operating point. Its FPR confidence and seed stability must be stated
prominently, and it should not be described as a free quality improvement.

### If `scale_event` is selected

The combined objectives are retained only because their benefit remains
consistent in the corrected factorial and five-seed confirmation. The paper
must still call P2 a pipeline result rather than attribute the gain solely to
input representation.

### If no candidate passes cleanly

Select the simplest stable candidate, report the corrected result as bounded
evidence, and make instability a central limitation. Do not launch a rescue
search.

## 10. Definition of Done

P2 is finalized when all of the following are true:

- [x] The canonical source and cache pass full provenance verification.
- [x] No legacy annotation result contributes to corrected final metrics.
- [x] The corrected objective factorial is complete.
- [x] The predeclared selection report is generated automatically.
- [x] Five-seed confirmation is explicitly not applicable because Gate 2
  selected no candidate or comparator.
- [x] External-background FPR confidence is reported.
- [x] Final P1/P2 quality and latency comparison is explicitly unsupported;
  only the compatible corrected reference is retained as context.
- [x] Per-class, event, duration, and failure diagnostics are complete.
- [x] The no-candidate disposition is frozen; no model configuration is
  promoted.
- [x] The immutable evidence bundle contains a valid `run.json` and inventory.
- [x] Active documentation has one consistent verdict.
- [x] Historical documents are clearly marked and no longer prescribe work.
- [x] Root and P2 tests pass.
- [x] `workspace doctor` passes.
- [x] The P2 pfcalcul queue is empty and all final outputs are collected.
- [x] Paper claims and limitations are written from the frozen evidence.

Once these conditions hold, further P2 model experiments require a new study
objective. They are not part of finalization.
