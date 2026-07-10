# Segmentation at Any Hardware Cost agent context

- Treat this as an independent nested repository and obey the workspace-root
  `AGENTS.md`.
- Put reusable code in `p2/` and CLIs in the existing grouped `scripts/`
  directories. Do not restore the deleted flat root commands.
- Import `detseg` and `p0` as installed packages; do not manipulate `sys.path`.
- Read registered inputs from `datasets/processed`, write regenerable feature
  caches to `datasets/interim/segmentation-at-any-hardware-cost`, and write run
  evidence to `artifacts/segmentation-at-any-hardware-cost`.
- Never create project-local `data/`, `results/`, caches, or virtualenvs.
- Verify with `.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests`
  and the smallest applicable cache/training smoke.
- Remote jobs are controlled by `orchestration/pfcalcul/`; read the workspace
  current-state and runbook before submission or synchronization.
