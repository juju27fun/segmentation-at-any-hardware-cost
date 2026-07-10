# P2 Codex Instructions

## PF Calcul Priority

- For pfcalcul GPU work, use the Jupyter RTX PRO runner over direct SSH or Slurm
  unless the user explicitly asks for Slurm or batch reliability matters.
- Do not launch GPU training directly over SSH. SSH is for enqueueing runner
  jobs, monitoring, collecting results, and explicit Slurm submissions.
- Before launching remote GPU work, read from the workspace root:

```text
PF_CALCUL_JUPYTER_FIRST_AGENT_PROMPT.md
PF_CALCUL_CURRENT_STATE.md
PF_CALCUL_JUPYTER_HANDOFF.md
PF_CALCUL_AGENT_RUNBOOK.md
```

The same prompt is symlinked inside `P2/` as
`PF_CALCUL_JUPYTER_FIRST_AGENT_PROMPT.md`.

- Check runner availability with:

```bash
cd /home/intern/Documents/Internship_jlb_2026
scripts/pfcalcul_jupyter_runner_status.sh
```

- If the runner is alive, enqueue GPU commands through:

```bash
scripts/pfcalcul_enqueue_jupyter_job.sh command -- '<command>'
```

- Do not run GPU training directly over SSH. SSH is for queueing runner jobs,
  monitoring, collecting results, and Slurm only when explicitly chosen.

## GPU Access

- Always run `PYTHONPATH=. P0/venv/bin/python P2/check_gpu_access.py --require-cuda`
  before launching long P2 training or the full evidence gate.
- `P2/run_p2_evidence_gate.sh` requires CUDA by default and fails before
  expensive work if CUDA is hidden.
- If normal execution reports CUDA unavailable but elevated/GPU-visible
  execution can run `nvidia-smi` and allocate a CUDA tensor, rerun the P2
  command in that GPU-visible execution namespace.
- Do not run the full evidence gate on CPU unless the user explicitly asks for
  it. For a deliberate CPU smoke, use:

```bash
P2_ALLOW_CPU=1 EPOCHS=1 bash P2/run_p2_evidence_gate.sh
```

## Evidence Gate

- Main command from the workspace root:

```bash
bash P2/run_p2_evidence_gate.sh
```

- The gate writes source preflights, cache audits, run JSONs, calibrated
  thresholds, diagnostics, and `evidence_gate_summary.{json,md}` under
  `P2/results/`.
- Generated `P2/data/` and `P2/results/` artifacts are local outputs and should
  not be treated as source.
