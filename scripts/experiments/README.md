# P2 Experiment Launchers

The P2 candidate-selection study is closed. Historical launchers remain
executable only to preserve methods and negative-result reproducibility; they
do not authorize new experiments.

## Executed Rejection Path

| Launcher | Role |
|---|---|
| `run_p2_final_objective_factorial.sh` | Corrected four-cell, three-seed objective factorial |
| `run_p2_factorial_rejection_freeze.sh` | Definitive Gate-2 rejection, evidence audit, and inventory |
| `run_p2_class_collapse_audit.sh` | Frozen-checkpoint decomposition with complete candidate counts |
| `finalize_p2_class_collapse_study.sh` | Writing-freeze synthesis, source archive, audit, and inventory |

## Closed Contingency Launchers

Gate A found no training-target or class-identity defect, so these launchers are
not authorized under the closed study. They remain only as protocol history.

| Launcher | Conditional role |
|---|---|
| `run_p2_final_confirmation.sh` | Unexecuted two-finalist, five-seed contingency |
| `run_p2_final_freeze.sh` | Unexecuted selected-candidate contingency |
| `run_p2_final_diagnostics.sh` | Historical diagnostic wrapper |

## Historical Launchers

| Launcher | Retained reason |
|---|---|
| `run_p2_evidence_gate.sh` | Original FPR 0.05 gate record |
| `run_p2_hard_c1_ablation.sh` | Early raw/multimodal baseline method |
| `run_p2_class_disambiguation_tuning.sh` | Rejected class-disambiguation search |
| `run_p2_event_gate_tuning.sh` | Rejected event-gate search |
| `run_p2_dcr_tuning.sh` | Rejected DCR branch |
| `run_p2_fcos_assignment_range_screen.sh` | Rejected FCOS range hypothesis |
| `run_p2_missed_long_recovery_screen.sh` | Rejected long-event recovery screen |

Do not submit historical launchers during finalization. Any future reuse needs a
new study objective, a new preregistration, and new artifact IDs.
