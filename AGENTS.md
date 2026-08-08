# P2 compact detection contract

- If `../workspace-repos.lock` exists, read `../AGENTS.md` first; Git roots do
  not inherit parent instructions.
- P2 is frozen as `reject_no_eligible_candidate_at_gate2`. No new training,
  five-seed confirmation, or historical roadmap unless the user explicitly
  authorizes the documented correctness-defect branch.
- Put reusable code in `p2/` and CLIs in grouped `scripts/`. Import installed
  `detseg` and `p0`; never restore flat commands or inject paths.
- Consume registered inputs, write regenerable features to
  `datasets/interim/segmentation-at-any-hardware-cost/` and manifested evidence
  to `artifacts/segmentation-at-any-hardware-cost/`. No local data, results,
  caches, venvs, or training smoke by default.
- Verify with `.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests`
  and source-only checks. Use root pfcalcul orchestration and read its runbook.
