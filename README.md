# Segmentation at Any Hardware Cost

Compact multimodal 1D detection proof pipeline. Reusable implementation is in
`p2/`; CLIs are grouped under `scripts/{data,training,calibration,audit,
summarization,experiments}/`.

## Workspace contract

- Source dataset: `particles2snr-f-dual-clean-c1-yolo-4class@v1`
- Generated feature caches: `datasets/interim/segmentation-at-any-hardware-cost/`
- Run artifacts: `artifacts/segmentation-at-any-hardware-cost/`
- Environment: `.venv`

P2 consumes `detseg` and `p0` as installed packages. It does not require path
injection or project-local copies of their source.

## Smoke workflow

From the workspace root:

```bash
.venv/bin/python segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py \
  --source datasets/processed/particles2snr-f-dual-clean-c1-yolo-4class/v1 \
  --background-source datasets/processed/noise/v1 \
  --output datasets/interim/segmentation-at-any-hardware-cost/smoke \
  --config segmentation-at-any-hardware-cost/configs/p2_v0_tcn_fcos_multimodal.yaml \
  --max-per-split 8 --overwrite

.venv/bin/python -m pytest -q segmentation-at-any-hardware-cost/tests
```

Use `scripts/training/train_p2_detection.py` for training and direct its
`--output-dir` to the P2 artifact root. See `docs/P2_DETECTION_PIPELINE_PLAN.md`
and `docs/EXPERIMENT_LOG.md` for methodology and historical evidence.
