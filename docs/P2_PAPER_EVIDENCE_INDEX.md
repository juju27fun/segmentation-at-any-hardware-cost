# P2 Paper Evidence Index

> **Superseded index (2026-07-13).** This map predates the content-identity
> audit. Its external-background and `n=730` guidance is withdrawn. Start from
> `P2_COMPLETE_STUDY_REPORT.md` and
> `artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_corrected_20260713`;
> use this file only to locate historical inputs cited by that report.

Date: 2026-07-12

Status: historical evidence map, superseded for paper-facing selection.

Artifact root:
`artifacts/segmentation-at-any-hardware-cost/p2_final_objective_factorial_e10`

Corrected Gate-A root:
`artifacts/segmentation-at-any-hardware-cost/p2_gate_a_corrected_external_background_20260712`

Historical supplementary root:
`artifacts/segmentation-at-any-hardware-cost/p2_final_class_collapse_audit_20260712`

Definitive writing-freeze root:
`artifacts/segmentation-at-any-hardware-cost/p2_writing_freeze_20260712`

Use the original root for training, quality, recall, class-collapse,
objective-effect, and latency evidence. Use the corrected root for all
external-background FPR/Wilson values and the final rejection rationale.
Use the writing-freeze root for root-cause mechanisms, recovery-policy results,
deterministic examples, corrected paper tables/figures, manuscript drafts, and
the stop decision. The historical supplementary root is retained but its
threshold-only interpretation is superseded.

## Decision and Audit

- `final_analysis/FINAL_DECISION.md`: original frozen Gate-2 record; its
  external-background claims are superseded.
- `final_analysis/final_decision.json`: machine-readable decision.
- `final_analysis/FINAL_EVIDENCE_AUDIT.md`: human-readable integrity and
  consistency audit.
- `final_analysis/final_evidence_audit.json`: machine-readable evidence audit.
- `final_protocol_audit.json`: preregistered protocol compliance.
- `artifact_inventory.sha256`: immutable file inventory and checksums.
- `run.json`: run manifest and final disposition.

## Tables

- `final_analysis/factorial_candidate_failures.csv`: candidate-level Gate-2
  failures.
- `final_analysis/objective_factorial_effects.csv`: paired objective effects and
  uncertainty.
- `final_analysis/class_collapse_table.csv`: per-variant known-class collapse.
- `summary.csv` and `leaderboard.md`: run-level factorial summaries.
- `calibrated_thresholds_final_standard.csv`: standard-background operating
  points.
- `calibrated_thresholds_final_stress.csv`: superseded; external rows were not
  loaded.
- Corrected `calibrated_thresholds_gate_a_corrected_stress.csv`: authoritative
  external-background stress results.

## Figures

- `final_analysis/figures/candidate_quality_uncertainty.png`
- `final_analysis/figures/stress_fpr_wilson_failures.png`
- `final_analysis/figures/known_class_ap_collapse.png`
- `final_analysis/figures/objective_factorial_effects.png`

## Supporting Records

- Final `ROOT_CAUSE_DECISION.md`: definitive corrected interpretation and stop.
- Final `PAPER_EVIDENCE_INDEX.md`: exact supplementary artifact map.
- Final `FINAL_EVIDENCE_AUDIT.md`: 24/24 scientific and archival checks.
- Final `paper/`: twelve tables, ten figures, and four manuscript sections.
- Final `final_analysis/operating_policy_by_run.csv`: validation-selected
  per-class product/raw recovery evidence.
- Final `provenance/p2_source_snapshot.tar.gz`: reconstructable source archive.

- `FINAL_OBJECTIVE_SELECTION.md`: Gate-2 selection result.
- `FINAL_DIAGNOSTICS.md`: factorial diagnostic summary.
- `final_analysis/corrected_paper_comparison_summary.json`: corrected P1/P2/P3
  comparison input retained with the decision.
- `final_analysis/corrected_provenance_audit.json`: frozen cache provenance
  evidence.
- `final_analysis/REPRODUCE_SUMMARIES.md`: summary regeneration command; write to
  a new directory.
- `final_analysis/code_snapshot/`: exact source revisions, patches, archives,
  and source checksums used at closure.

Repository context is in `P2_FINALIZATION_EXECUTION_LOG.md`. The definitive
interpretation and writing handoff are in `P2_WRITING_FREEZE.md`; historical
plans do not authorize additional P2 experimentation.
