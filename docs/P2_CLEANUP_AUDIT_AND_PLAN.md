# P2 Cleanup Audit and Plan

Date: 2026-07-11

Status: immediate cleanup executed and verified. Deferred cross-project and
post-correctness-audit cleanup remains intentionally untouched.

Scope:

- nested repository: `segmentation-at-any-hardware-cost`;
- P2 artifacts under the workspace `artifacts/` root;
- P2 orchestration under `orchestration/pfcalcul/`;
- P2-related cross-project collections where they can be classified safely.

This report protects the frozen scientific evidence while reducing ambiguous
launch surfaces, stale generated state, and obsolete active guidance.

## Execution Result

The approved immediate cleanup was executed on 2026-07-11:

- added `docs/README.md` as the authoritative documentation map;
- added `docs/P2_PAPER_EVIDENCE_INDEX.md` for manuscript-facing evidence;
- replaced the obsolete task backlog with the closed study status and bounded
  remaining work;
- classified launchers as executed rejection, correctness-defect contingency,
  or historical;
- removed the remaining `PYTHONPATH=.` command from documentation;
- made factorial-rejection manifest finalization idempotent and added a
  regression test;
- removed the unreferenced `scripts/data/p2_multimodal_dataset.py`
  compatibility re-export after a workspace-wide reference search;
- quarantined the invalid readiness-only artifact at
  `/home/intern/Documents/Internship_jlb_2026_archive/2026-07-11/artifacts/gate_jupyter_detector_hardbg_screen-56b72b61a309`;
- recorded quarantine tree digest
  `e8db4f70b7c77590475571a268c09382bf4a1860653281a115c81e410c09dbf8`,
  with deletion review no earlier than 2026-08-10;
- removed ignored Python and pytest caches after verification.

Verification completed before generated-cache removal:

- nested suite: 103 tests passed in 2.52 seconds;
- root workspace suite: passed;
- `workspace doctor`: healthy;
- final artifact validation: passed;
- final evidence audit: passed with zero failures;
- final inventory check: passed;
- inventory-file SHA-256 remained
  `9533c03e08b657a0c362a10e466bf982be20607ade8686897feab6251c2ea7c9`;
- `git diff --check`: passed.

No dataset, feature cache, checkpoint, registry record, final artifact, root
orchestration file, contingency launcher, or cross-project snapshot was moved
or deleted.

## 1. Executive Finding

The nested P2 repository is not suffering from storage bloat:

- repository working tree excluding workspace artifacts: about 4.6 MB;
- Python/pytest generated caches: about 1.1 MB;
- documentation: about 512 KB;
- source and scripts: about 1.6 MB;
- tests: about 472 KB.

The main cleanup problems are:

1. a stale, invalid 16 KB readiness artifact with deleted `P2/...` paths;
2. active and historical launchers sharing the same directories;
3. historical documents that still contain executable-looking old commands;
4. a closed `TASKS.md` that retains an obsolete unchecked backlog;
5. success-path finalization code that was never executed but remains
   temporarily relevant to the planned correctness audit;
6. about 4.0 GB of cross-project remote collections, including approximately
   2.5 GB of unreferenced timestamp-only cumulative snapshots that require a
   separate P1/P2/P3 deduplication audit before quarantine.

The correct strategy is conservative:

- keep reusable implementation and all cheap tests;
- keep immutable final evidence and negative-result history;
- remove generated caches;
- quarantine the stale readiness-only artifact;
- improve documentation and launcher indexing;
- defer deletion of contingency finalization code until the class-collapse
  correctness audit is complete;
- do not delete cross-project snapshots from a P2-only cleanup.

## 2. Safety Rules

Cleanup must obey these rules:

- Never modify or delete the immutable final bundle.
- Never delete a dataset, cache, checkpoint, or remote collection without a
  manifest/provenance and reference audit.
- Use workspace quarantine for generated artifacts with uncertain value.
- Do not rewrite historical evidence to look current; label and index it.
- Do not remove tests merely because the tested research branch was negative.
- Do not touch concurrent P1/MOMENT changes in the root repository.
- Do not move root orchestration files while active root tests or P1 jobs may
  still reference their paths.
- Preserve failed-attempt logs and source snapshots used by the final study.
- Run root and nested tests separately after every structural cleanup phase.

## 3. Audit Results

### 3.1 Test suite

Result:

- 102 P2 tests;
- approximately 2.5 seconds total runtime;
- slowest test approximately 0.41 seconds;
- historical augmentation, DCR, post-decode, and readiness tests are all cheap.

Decision: keep the full test suite. There is no meaningful smoke-test burden to
recover by deleting historical tests.

### 3.2 Final evidence bundle

Path:

`artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10`

Audit:

- size: about 133 MB;
- files: 12 run manifests and 12 checkpoints plus calibration/diagnostics;
- all 12 checkpoint SHA-256 hashes are unique;
- artifact manifest validation passes;
- complete artifact inventory verification passes;
- historical supplementary evidence audit passed 16/16 packaging checks; the
  definitive writing-freeze audit later passed 24/24 checks;
- source snapshot is present;
- paper-facing tables and figures are present.

Decision: keep unchanged. Do not deduplicate internal copies or move
checkpoints out of this bundle. Its immutability is more valuable than the
small space savings.

### 3.3 Stale readiness artifact

Path:

`artifacts/segmentation-at-any-hardware-cost/gate_jupyter_detector_hardbg_screen`

Audit:

- size: about 16 KB;
- contains only readiness JSON/Markdown;
- contains no model outputs;
- has no `run.json` and fails workspace artifact validation;
- points to deleted flat `P2/...` commands and outputs;
- is regenerable from the historical readiness script;
- is not referenced by active documentation or final evidence.

Decision: quarantine, then delete after quarantine-manifest review. It is not
scientific evidence.

### 3.4 Generated interpreter/test state

Paths:

- `.pytest_cache/`;
- `p2/__pycache__/`;
- `scripts/**/__pycache__/`;
- `tests/__pycache__/`.

Audit:

- total size approximately 1.1 MB;
- all are ignored by Git;
- all are fully regenerable;
- no research evidence is present.

Decision: delete immediately during cleanup. This is hygiene, not meaningful
storage recovery.

### 3.5 Local P2 caches

Audit:

- no local directories currently exist under
  `datasets/interim/segmentation-at-any-hardware-cost/`;
- the final corrected cache exists remotely and is represented by provenance
  evidence in the immutable bundle.

Decision: nothing to clean locally. Do not create a project-local cache copy.

### 3.6 Cross-project remote collections

Audit:

- total size: about 4.0 GB;
- named collections contain P1/P2/P3 latency, corrected comparison, raw
  objective, and channel-confirmation evidence;
- many timestamp-only directories are cumulative snapshots containing mixed
  P1, P2, P3, logs, and cross-project outputs;
- twelve timestamp-only, currently unreferenced directories total about 2.5 GB:
  - `20260709_103840`;
  - `20260709_110112`;
  - `20260709_112108`;
  - `20260709_133937`;
  - `20260709_152343`;
  - `20260709_163913`;
  - `20260709_182901`;
  - `20260709_191922`;
  - `20260709_195017`;
  - `20260709_202440`;
  - `20260710_000225`;
  - `20260710_113021`.

Decision: do not delete in this cleanup. Create a separate cross-project
deduplication report proving that every unique file is represented in a named,
manifested collection before quarantine. These directories may contain unique
P1/P3 evidence even when no current document names them.

### 3.7 Finalization registry and logs

Paths:

- `artifacts/cross-project/remote-pfcalcul/registry/`;
- `artifacts/cross-project/remote-pfcalcul/p2_finalization/logs/`.

Audit:

- registry size: about 12 KB;
- finalization logs: about 204 KB;
- logs preserve failed migrations, cancelled correctness attempts, the final
  factorial, and rejection freeze;
- two registry entries represent freeze jobs `23479411` and `23479412`;
- they are not byte-identical: the first preserves the original
  `selection_execution_status=failed_selection`, while the rerun records
  `complete` due non-idempotent manifest update behavior.

Decision: keep both registry entries and all logs. They are tiny and explain
the final provenance. Fix the finalizer's manifest update to use `setdefault`
before any future rerun, but do not rewrite historical registry files.

## 4. Keep Active

### 4.1 Core reusable implementation

Keep active:

- `p2/cache.py`;
- `p2/dataset.py`;
- `p2/features.py`;
- `p2/modeling.py`;
- `p2/evaluation.py`;
- `p2/calibration.py`;
- `p2/thresholding.py`;
- `p2/diagnostics.py`;
- `p2/finalization.py`;
- `p2/bootstrap.py` as installed-package validation until its callers are
  simplified deliberately.

Reason: these modules support the planned frozen-checkpoint root-cause audit
and preserve the final protocol implementation.

### 4.2 Active grouped CLIs

Keep active:

- cache/source verification CLIs under `scripts/data/`;
- `scripts/training/train_p2_detection.py` for reproducibility and conditional
  correctness reruns only;
- global calibration and evaluation CLIs;
- `scripts/audit/diagnose_p2_run.py`;
- `scripts/audit/analyze_p2_errors.py`;
- `scripts/audit/audit_p2_final_evidence.py`;
- `scripts/summarization/aggregate_p2_runs.py`;
- `scripts/summarization/summarize_p2_finalization.py`;
- `scripts/summarization/finalize_p2_factorial_rejection.py`.

`analyze_p2_errors.py` currently has no documentation reference but is directly
relevant to the class-collapse root-cause work. Document it rather than delete
it.

### 4.3 Executed finalization launchers

Keep active until the paper audit is complete:

- `scripts/experiments/run_p2_final_objective_factorial.sh`;
- `scripts/experiments/run_p2_factorial_rejection_freeze.sh`;
- root Slurm wrappers for those two launchers;
- `orchestration/pfcalcul/scripts/collect_p2_finalization_results.sh`.

Reason: these are the exact executed/reproduction paths for final evidence.

### 4.4 Active documentation

Keep active and easy to discover:

- `README.md`;
- `docs/EXPERIMENT_LOG.md`;
- `docs/P2_FINAL_2_3_DAY_ROOT_CAUSE_AND_WRITING_PLAN.md`;
- the immutable `FINAL_DECISION.md` and `FINAL_EVIDENCE_AUDIT.md`.

Add `docs/README.md` as the authoritative document index.

## 5. Keep as Historical Evidence

### 5.1 Historical implementation

Keep, but label through indexes rather than treating as active:

- `p2/augmentation.py`;
- `p2/dcr.py`;
- `p2/post_decode_audit.py`;
- DCR training/data/refinement CLIs;
- per-class and duration calibration CLIs;
- augmentation, class-disambiguation, DCR, event-gate, hard-background, and
  post-decode summarizers.

Reason: these modules support documented negative results and cost almost
nothing. Deleting them would make the negative-result narrative harder to
verify.

### 5.2 Historical launchers

Keep for now under the existing grouped directory:

- `run_p2_class_disambiguation_tuning.sh`;
- `run_p2_dcr_tuning.sh`;
- `run_p2_event_gate_tuning.sh`;
- `run_p2_evidence_gate.sh`;
- `run_p2_fcos_assignment_range_screen.sh`;
- `run_p2_hard_c1_ablation.sh`;
- `run_p2_missed_long_recovery_screen.sh`.

They are already classified in `scripts/experiments/README.md`. Do not move
them yet because root orchestration and historical documentation still refer
to exact paths.

After manuscript freeze, either:

1. leave them in place with a strong historical banner; or
2. move them in one mechanical migration to
   `scripts/experiments/historical/`, updating every reference and test.

Do not perform piecemeal moves.

### 5.3 Historical documentation

Keep:

- `docs/P2_FINALIZATION_PLAN.md` as preregistration;
- `docs/P2_FINALIZATION_EXECUTION_LOG.md` as audit trail;
- `docs/P2_AUGMENTATION_ROADMAP.md` as design/history;
- `docs/P2_AUGMENTATION_NEGATIVE_RESULTS.md`;
- `docs/P2_DETECTION_PIPELINE_PLAN.md`;
- `docs/P2_EVIDENCE_GATE.md`;
- `docs/P2_FCOS_LONG_EVENT_ASSIGNMENT_AUDIT.md`;
- `docs/augmentation_postmortem_assets/`.

These documents total well below 1 MB and provide scientific traceability.
Their problem is navigation and stale imperative language, not size.

## 6. Temporary Keep Until the Root-Cause Audit

The following success-path files were never used to produce final evidence:

- `scripts/experiments/run_p2_final_confirmation.sh`;
- `scripts/experiments/run_p2_final_diagnostics.sh`;
- `scripts/experiments/run_p2_final_freeze.sh`;
- `scripts/summarization/finalize_p2_study.py`;
- `tests/test_finalize_p2_study.py`;
- root Slurm wrappers for final confirmation, diagnostics, and selected-candidate
  freeze.

Normally these would be dead-code candidates after a definitive rejection.
However, the planned 2-3 day audit allows one contingency:

- if an evaluation-only correctness defect is proven and the unchanged Gate-2
  selector produces an eligible candidate, five-seed confirmation becomes
  authorized.

Decision: keep these files until Gate A of the root-cause audit is complete.

After Gate A:

- if no correctness defect exists, archive or delete this unexecuted success
  path and its dedicated tests/wrappers;
- if an evaluator defect exists, keep and use it only after all twelve frozen
  checkpoints are reevaluated under the repaired evaluator;
- never use it to bypass the current rejection without a correctness finding.

## 7. Delete or Quarantine Candidates

### 7.1 Immediate safe deletion

Delete ignored generated state:

- `.pytest_cache/`;
- every `__pycache__/` directory;
- every `*.pyc` file.

Expected recovery: approximately 1.1 MB.

### 7.2 Immediate quarantine

Quarantine:

`artifacts/segmentation-at-any-hardware-cost/gate_jupyter_detector_hardbg_screen`

Reason:

`stale readiness-only artifact; no run manifest or model evidence; references deleted flat P2 paths; superseded by final Gate-2 evidence`

After reviewing the generated quarantine manifest, delete it permanently or
retain it only in quarantine.

### 7.3 Small compatibility wrapper candidate

Candidate:

`scripts/data/p2_multimodal_dataset.py`

Audit:

- contains only backward-compatible re-exports from `p2.dataset`;
- has no in-repository references;
- is not an active CLI;
- retaining it is harmless, but its purpose conflicts with the goal of removing
  compatibility surfaces.

Decision: delete after a repository-wide import search including external
notebooks, or retain with a deprecation comment until manuscript freeze. This
is low priority and saves almost no space.

### 7.4 Historical standalone summarizer candidate

Candidate:

`scripts/summarization/summarize_p2_augmentation_screening.py`

Audit:

- no current code/doc/orchestration reference by filename;
- implements the historical Stage-3 augmentation summary;
- its output is discussed in the retained negative-results documents.

Decision: keep as historical reproducibility code. Add it to the historical
index rather than delete it.

## 8. Documentation Cleanup

### 8.1 Add an authoritative documentation index

Create `docs/README.md` with three groups:

1. active writing/root-cause documents;
2. frozen finalization evidence and protocol;
3. historical design and negative-result records.

Every historical document should link back to this index.

### 8.2 Simplify `TASKS.md`

The current file is explicitly closed but still contains 60+ lines of unchecked
historical tasks. Replace it with a short status page containing:

- the final rejection disposition;
- the active root-cause plan link;
- a statement that old unchecked work is superseded;
- final evidence links;
- no historical checklist.

The old checklist remains recoverable from Git history and does not need to
stay in the active root.

### 8.3 Replace the README smoke workflow

The current README still leads with a cache-build/training smoke command even
though the study is closed. Replace it with a verification workflow:

- P2 unit tests;
- final evidence audit;
- artifact validation;
- checksum verification.

Move the cache-build example to the historical detection methodology document.

### 8.4 Remove imperative language from historical documents

Do not rewrite their results. Change only headings or short banners:

- rename `Next Direction` in augmentation negative results to
  `Historical Follow-up Considered`;
- mark all command blocks in the augmentation roadmap as historical
  reproduction commands;
- remove the remaining `PYTHONPATH=.` example from the roadmap;
- state that old `P2/...` paths are recorded provenance, not executable paths;
- change the finalization plan's status from "authoritative plan" to
  "completed preregistration record".

### 8.5 Add a paper-facing evidence index

Create one short document that links:

- final decision;
- evidence audit;
- candidate failure table;
- objective effects;
- class-collapse table;
- four final figures;
- final protocol and execution log;
- root-cause plan and later root-cause outputs.

This prevents writers from searching historical directories and accidentally
using superseded numbers.

## 9. Root Orchestration Cleanup

The root contains many historical P2 Jupyter and Slurm wrappers. Several still
reference:

- `P2/data`;
- `P2/results`;
- `P2/venv`;
- the retained legacy remote workspace;
- deleted flat P2 commands.

Do not run or delete these wrappers in the immediate nested cleanup because:

- the root worktree has concurrent P1 changes;
- root tests reference some exact wrapper paths;
- historical remote collections use them for provenance;
- moving them is a cross-project migration, not a P2 code cleanup.

Recommended later action:

1. create `orchestration/pfcalcul/archive/p2_pre_finalization/`;
2. classify every P2 wrapper as final/reusable or historical;
3. retain active collectors and final executed wrappers in place;
4. move stale Jupyter/search/smoke wrappers mechanically;
5. update all root tests and docs in the same change;
6. add a guard preventing archived wrappers from submission;
7. run the full root suite;
8. record the move in a root orchestration migration note.

Immediate keep in place:

- final factorial wrapper;
- factorial rejection freeze wrapper;
- final artifact collector;
- generic background stress and latency tools still used by cross-project
  reporting.

## 10. Cross-Project Snapshot Deduplication

This is a separate optional cleanup capable of recovering approximately 2.5 GB
or more.

Before quarantine, produce for every candidate snapshot:

- complete relative-path inventory;
- SHA-256 for every file;
- set of hashes unique to that snapshot;
- named canonical collection containing each non-unique file;
- references from docs, run manifests, and registries;
- P1/P2/P3 ownership classification.

A snapshot may be quarantined only if:

- it has zero unique evidence files, or every unique file is copied into a
  named manifested collection;
- no active document or run manifest references its path;
- P1 and P3 owners agree it is superseded;
- the quarantine manifest records original path, size, hash inventory, reason,
  and replacement collection.

Do not infer duplication only from matching directory structure or increasing
snapshot size.

## 11. Recommended Execution Sequence

### Phase 1 - Safe hygiene

1. Delete ignored Python and pytest caches.
2. Run the P2 suite to prove regeneration works.
3. Dry-run workspace quarantine for the stale readiness artifact.
4. Review the quarantine manifest.
5. Execute quarantine with approval.
6. Validate the immutable final bundle again.

### Phase 2 - Documentation consolidation

1. Add `docs/README.md`.
2. Simplify `TASKS.md`.
3. Replace README smoke workflow with verification commands.
4. Relabel historical imperative headings and command blocks.
5. Add the paper-facing evidence index.
6. Run link/path checks and `git diff --check`.

### Phase 3 - Small code hygiene

1. Fix final rejection finalizer idempotence using `setdefault`.
2. Document `analyze_p2_errors.py` as the starting root-cause CLI.
3. Decide whether to remove the compatibility re-export module.
4. Keep all cheap regression tests.
5. Run the full nested suite.

### Phase 4 - Root-cause audit

Execute the separate 2-3 day plan. Do not delete the contingency success path
before Gate A.

### Phase 5 - Post-audit closure

If no correctness defect is found:

1. remove/archive the unexecuted positive-selection confirmation/freeze path;
2. update root Slurm contract tests;
3. mark the rejection path as the only final P2 launcher;
4. freeze the root-cause supplementary bundle;
5. rerun root and nested suites;
6. stop P2 work.

### Phase 6 - Optional cross-project storage cleanup

Run the separate remote snapshot hash/subset audit and request explicit approval
before quarantining any mixed-project collection.

## 12. Verification After Cleanup

Required checks:

```bash
.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests
.venv/bin/python -m pytest -q tests
.venv/bin/workspace doctor
.venv/bin/workspace artifacts validate \
  artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10
sha256sum -c \
  artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10/artifact_inventory.sha256
git diff --check
git -C segmentation-at-any-hardware-cost diff --check
```

Also verify:

- no broken links in active documentation;
- no active command contains `PYTHONPATH` or a flat `P2/...` path;
- no P2 job or Jupyter process remains;
- final evidence audit still passes;
- the final bundle has not changed;
- quarantine manifests exist for every moved generated artifact.

## 13. Approval Boundaries

The following actions are safe to execute as one immediate cleanup change:

- delete ignored interpreter/test caches;
- consolidate documentation and navigation;
- fix finalizer idempotence;
- add tests for the idempotence fix;
- dry-run quarantine of the stale readiness artifact.

Request explicit approval before:

- executing quarantine of the stale readiness artifact;
- deleting the compatibility re-export module;
- deleting or moving final success-path contingency code;
- moving root orchestration wrappers;
- quarantining any cross-project remote snapshot;
- deleting any checkpoint, registered dataset, cache, registry entry, or log.

## 14. Expected Result

After the immediate cleanup:

- the repository opens on one final conclusion and one active root-cause plan;
- historical evidence remains available but is not presented as active work;
- no stale generated readiness artifact remains in the canonical artifact root;
- no ignored Python/test cache remains;
- the final evidence bundle is unchanged and validated;
- all 103 P2 tests remain, including the new idempotence regression test;
- the contingency path remains available only until the correctness gate;
- root mixed-project collections remain untouched pending a dedicated audit.

The cleanup should improve clarity substantially while reclaiming little local
space. Any major storage recovery must come from the separately governed
cross-project snapshot deduplication, not from deleting P2 research code or
evidence.
