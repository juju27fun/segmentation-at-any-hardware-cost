#!/usr/bin/env python3
"""Audit P2 label and feature distributions by class."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


CLASS_NAMES = ["2um", "4um", "10um"]


def _load_channels(root: Path) -> list[str]:
    stats = json.loads((root / "feature_stats.json").read_text(encoding="utf-8"))
    return [str(name) for name in stats["channels"]]


def _load_manifest(root: Path) -> list[dict]:
    with (root / "manifest.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_labels(path: Path) -> list[tuple[int, float, float]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(float(parts[0])), float(parts[1]), float(parts[2])))
    return rows


def _event_feature_stats(features: np.ndarray, channels: list[str], center: float, width: float) -> dict:
    length = features.shape[-1]
    left = max(0, int(round((center - width / 2.0) * length)))
    right = min(length, int(round((center + width / 2.0) * length)))
    if right <= left:
        right = min(length, left + 1)
    window = features[:, left:right]
    out = {
        "width_norm": width,
        "width_samples": right - left,
    }
    for name in ("signal", "hilbert_envelope", "log_hilbert_envelope", "envelope_derivative"):
        if name in channels:
            idx = channels.index(name)
            values = window[idx].astype(np.float64, copy=False)
            out[f"{name}_mean"] = float(np.mean(values))
            out[f"{name}_abs_mean"] = float(np.mean(np.abs(values)))
            out[f"{name}_abs_max"] = float(np.max(np.abs(values)))
    for idx, name in enumerate(channels):
        if name.startswith("stft_band_energy_"):
            values = window[idx].astype(np.float64, copy=False)
            out[f"{name}_mean"] = float(np.mean(values))
    return out


def _summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def audit(root: Path, max_rows_per_split: int | None = None) -> dict:
    channels = _load_channels(root)
    manifest = _load_manifest(root)
    rows_by_split = defaultdict(list)
    for row in manifest:
        rows_by_split[row["split"]].append(row)

    metrics: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    file_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for split, rows in rows_by_split.items():
        for idx, row in enumerate(rows):
            if max_rows_per_split is not None and idx >= max_rows_per_split:
                break
            labels = _load_labels(root / row["label_path"])
            if not labels:
                file_counts[split]["background"] += 1
                continue
            features = np.load(root / row["feature_path"]).astype(np.float32, copy=False)
            for cid, center, width in labels:
                if 0 <= cid < len(CLASS_NAMES):
                    name = CLASS_NAMES[cid]
                else:
                    name = "unclear"
                file_counts[split][name] += 1
                if 0 <= cid < len(CLASS_NAMES):
                    event_stats = _event_feature_stats(features, channels, center, width)
                    for key, value in event_stats.items():
                        metrics[split][name][key].append(float(value))

    summary = {
        "root": str(root),
        "channels": channels,
        "label_counts": {split: dict(counts) for split, counts in file_counts.items()},
        "class_feature_summary": {},
    }
    for split, class_data in metrics.items():
        summary["class_feature_summary"][split] = {}
        for class_name, feature_data in class_data.items():
            summary["class_feature_summary"][split][class_name] = {
                key: _summarize(values)
                for key, values in sorted(feature_data.items())
            }
    return summary


def _write_csv(path: Path, report: dict) -> None:
    fields = ["split", "class_name", "metric", "n", "mean", "std", "p10", "p50", "p90"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for split, class_data in report["class_feature_summary"].items():
            for class_name, metric_data in class_data.items():
                for metric, stats in metric_data.items():
                    writer.writerow(
                        {
                            "split": split,
                            "class_name": class_name,
                            "metric": metric,
                            **stats,
                        }
                    )


def _write_markdown(path: Path, report: dict) -> None:
    lines = ["# P2 Class Feature Audit", "", "## Label Counts", ""]
    for split, counts in report["label_counts"].items():
        lines.append(f"### {split}")
        lines.append("")
        lines.append("| Class | Count |")
        lines.append("|---|---:|")
        for name, count in sorted(counts.items()):
            lines.append(f"| {name} | {count} |")
        lines.append("")
    lines.extend(["## Key Feature Medians", "", "| Split | Class | Width samples p50 | Envelope abs mean p50 | Signal abs max p50 |", "|---|---|---:|---:|---:|"])
    for split, class_data in report["class_feature_summary"].items():
        for class_name, metric_data in class_data.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        split,
                        class_name,
                        _fmt(metric_data.get("width_samples", {}).get("p50")),
                        _fmt(metric_data.get("hilbert_envelope_abs_mean", {}).get("p50")),
                        _fmt(metric_data.get("signal_abs_max", {}).get("p50")),
                    ]
                )
                + " |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{float(value):.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--max-rows-per-split", type=int, default=None)
    parser.add_argument("--output-prefix", default="class_feature_audit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    report = audit(root, max_rows_per_split=args.max_rows_per_split)
    json_path = root / f"{args.output_prefix}.json"
    csv_path = root / f"{args.output_prefix}.csv"
    md_path = root / f"{args.output_prefix}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(csv_path, report)
    _write_markdown(md_path, report)
    print(json.dumps({"status": "ok", "root": str(root)}, indent=2))


if __name__ == "__main__":
    main()
