# Segmentation at Any Hardware Cost

Compact multimodal 1D detection proof pipeline. Reusable implementation is in
`p2/`; CLIs are grouped under `scripts/{data,training,calibration,audit,
summarization,experiments}/`.

P2 is finalized with disposition `reject_no_eligible_candidate_at_gate2`.
None of the four corrected raw-input objective variants passed the
predeclared three-seed class-stability gate, so five-seed confirmation was not
authorized and no final P2 candidate is retained. A publication audit found
that the purported 305-row external-background pool overlaps cache training,
validation, and test data; that population and the 730 denominator are
withdrawn. On 425 canonical held-out backgrounds, 11/12 checkpoints pass point
FPR and 4/12 pass the Wilson-upper gate. A content-disjoint sensitivity set of
402 backgrounds yields 11/12 and 3/12 passes, respectively.
The final frozen-checkpoint audit finds abundant localized low-score candidates,
but a validation-selected recovery experiment shows that neither per-class
thresholds nor raw class scoring rescues known-class AP. The definitive
interpretation is insufficiently separable and stable class-score ranking and
calibration, especially for `2um`, rather than absent event proposals or a
threshold-only defect.

Definitive evidence:

- `docs/P2_COMPLETE_STUDY_REPORT.md`
- Corrected publication freeze:
  `../artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713/`
- Corrected publication assets:
  `../artifacts/segmentation-at-any-hardware-cost/p2_manuscript_assets_corrected_20260713/`
- `../artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10/final_analysis/FINAL_DECISION.md`
- `../artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10/final_analysis/FINAL_EVIDENCE_AUDIT.md`
- `docs/P2_FINALIZATION_EXECUTION_LOG.md`
- `docs/P2_PAPER_EVIDENCE_INDEX.md`
- `docs/P2_GATE_A_CORRECTNESS_AUDIT.md`
- Superseded historical threshold-decomposition input:
  `../artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_20260712/ROOT_CAUSE_DECISION.md`
- Superseded 2026-07-12 writing freeze:
  `../artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_20260712/ROOT_CAUSE_DECISION.md`
- `docs/P2_WRITING_FREEZE.md`

The final 2-3 day correctness, root-cause, and writing package is complete.
`docs/P2_FINAL_2_3_DAY_ROOT_CAUSE_AND_WRITING_PLAN.md` is retained as its
executed protocol.

Cleanup classification and approval boundaries:
`docs/P2_CLEANUP_AUDIT_AND_PLAN.md`.

The authoritative documentation map is `docs/README.md`.

## Workspace contract

- Source dataset: `particles2snr-f-dual-clean-c1-yolo-4class@v1`
- Generated feature caches: `datasets/interim/segmentation-at-any-hardware-cost/`
- Run artifacts: `artifacts/segmentation-at-any-hardware-cost/`
- Environment: `.venv`

P2 consumes `detseg` and `p0` as installed packages. It does not require path
injection or project-local copies of their source.

## Verification workflow

From the workspace root:

```bash
.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests
.venv/bin/python segmentation-at-any-hardware-cost/scripts/audit/audit_p2_final_evidence.py \
  --factorial-dir artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10 \
  --provenance-audit artifacts/cross-project/remote-pfcalcul/20260710_p2_dual_clean_channel_confirm_e10_a30/cache_provenance/feature_cache_audit.json \
  --factorial-rejection
.venv/bin/workspace artifacts validate \
  artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10
sha256sum -c \
  artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_20260712/artifact_inventory.sha256
```

Cache building and training commands are retained for historical reproduction
or for the conditional correctness-defect branch only. See
`docs/P2_DETECTION_PIPELINE_PLAN.md` and `docs/EXPERIMENT_LOG.md` for methodology
and historical evidence. Historical roadmaps and evidence gates do not
independently authorize new experiments. Launcher status is recorded in
`scripts/experiments/README.md`.
