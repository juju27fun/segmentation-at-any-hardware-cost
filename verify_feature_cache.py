#!/usr/bin/env python3
"""Verify a P2 multimodal feature cache."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover - optional runtime dependency.
    yaml = None


def _load_yaml(path: Path) -> dict:
    if yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _check_label(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"missing label file: {path}"]
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                errors.append(f"{path}:{lineno}: expected 3 columns")
                continue
            try:
                cid = int(float(parts[0]))
                center = float(parts[1])
                width = float(parts[2])
            except ValueError:
                errors.append(f"{path}:{lineno}: non-numeric label")
                continue
            if cid < 0:
                errors.append(f"{path}:{lineno}: negative class id")
            if not (0.0 <= center <= 1.0):
                errors.append(f"{path}:{lineno}: center out of range")
            if not (0.0 < width <= 1.0):
                errors.append(f"{path}:{lineno}: width out of range")
            if center - width / 2 < -1e-6 or center + width / 2 > 1.0 + 1e-6:
                errors.append(f"{path}:{lineno}: interval outside signal")
    return errors


def verify(root: Path, max_files: int | None = None) -> dict:
    dataset_yaml = root / "dataset.yaml"
    manifest_path = root / "manifest.csv"
    stats_path = root / "feature_stats.json"
    errors: list[str] = []
    warnings: list[str] = []

    if not dataset_yaml.is_file():
        errors.append(f"missing dataset.yaml: {dataset_yaml}")
        meta = {}
    else:
        meta = _load_yaml(dataset_yaml)
    if not manifest_path.is_file():
        errors.append(f"missing manifest.csv: {manifest_path}")
        rows = []
    else:
        with manifest_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    if not stats_path.is_file():
        errors.append(f"missing feature_stats.json: {stats_path}")
        stats = {}
    else:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))

    expected_channels = len(stats.get("channels", []))
    expected_length = int((meta.get("signal_lengths") or {}).get("particles", 0) or 0)
    checked = 0
    split_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    channel_min = None
    channel_max = None

    for row in rows:
        if max_files is not None and checked >= max_files:
            break
        checked += 1
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1
        kind_counts[row["source_kind"]] = kind_counts.get(row["source_kind"], 0) + 1
        feature_path = root / row["feature_path"]
        label_path = root / row["label_path"]
        if not feature_path.is_file():
            errors.append(f"missing feature: {feature_path}")
            continue
        features = np.load(feature_path)
        if features.ndim != 2:
            errors.append(f"{feature_path}: expected shape (C, L), got {features.shape}")
            continue
        if expected_channels and features.shape[0] != expected_channels:
            errors.append(
                f"{feature_path}: expected {expected_channels} channels, "
                f"got {features.shape[0]}"
            )
        if expected_length and features.shape[1] != expected_length:
            errors.append(
                f"{feature_path}: expected length {expected_length}, "
                f"got {features.shape[1]}"
            )
        if features.dtype != np.float32:
            warnings.append(f"{feature_path}: dtype is {features.dtype}, expected float32")
        if not np.isfinite(features).all():
            errors.append(f"{feature_path}: contains NaN or Inf")
        row_min = features.min(axis=1)
        row_max = features.max(axis=1)
        channel_min = row_min if channel_min is None else np.minimum(channel_min, row_min)
        channel_max = row_max if channel_max is None else np.maximum(channel_max, row_max)
        errors.extend(_check_label(label_path))

    result = {
        "status": "pass" if not errors else "fail",
        "root": str(root),
        "checked_files": checked,
        "total_manifest_rows": len(rows),
        "split_counts_checked": split_counts,
        "source_kind_counts_checked": kind_counts,
        "expected_channels": expected_channels,
        "expected_length": expected_length,
        "channel_min_checked": channel_min.tolist() if channel_min is not None else None,
        "channel_max_checked": channel_max.tolist() if channel_max is not None else None,
        "errors": errors,
        "warnings": warnings,
    }
    (root / "feature_cache_audit.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="P2 feature-cache root.")
    parser.add_argument("--max-files", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify(Path(args.root), max_files=args.max_files)
    print(
        json.dumps(
            {
                "status": result["status"],
                "errors": len(result["errors"]),
                "warnings": len(result["warnings"]),
                "checked_files": result["checked_files"],
            },
            indent=2,
        )
    )
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
