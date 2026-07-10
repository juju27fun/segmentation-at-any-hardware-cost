#!/usr/bin/env python3
"""Inspect P2 event durations against exact FCOS assignment geometry."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


CLASS_NAMES = ("2um", "4um", "10um", "unclear")
DURATION_BIN_NAMES = ("short", "medium", "long", "very_long")


def _read_manifest(root: Path) -> list[dict[str, str]]:
    with (root / "manifest.csv").open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_labels(path: Path) -> list[tuple[int, float, float]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            rows.append((int(float(parts[0])), float(parts[1]), float(parts[2])))
    return rows


def _default_ranges(strides: list[int], multipliers: list[float] | None) -> list[tuple[float, float]]:
    if multipliers is None:
        multipliers = [32.0, 64.0] if len(strides) == 3 else [8.0 * (2**idx) for idx in range(len(strides) - 1)]
    if len(multipliers) != len(strides) - 1:
        raise ValueError("range multipliers must have len(strides)-1 values")
    edges = [0.0] + [float(strides[-1]) * float(mult) for mult in multipliers] + [1e8]
    return [(edges[idx], edges[idx + 1]) for idx in range(len(strides))]


def _duration_edges(widths: np.ndarray) -> list[float]:
    if widths.size == 0:
        return []
    return [float(value) for value in np.quantile(widths, [0.25, 0.50, 0.75])]


def _duration_bin(width: float, edges: list[float]) -> str:
    if len(edges) != 3:
        return "unknown"
    idx = int(np.searchsorted(np.asarray(edges, dtype=np.float64), float(width), side="right"))
    return DURATION_BIN_NAMES[min(max(idx, 0), len(DURATION_BIN_NAMES) - 1)]


def _assign_row(
    labels: list[tuple[int, float, float]],
    input_length: int,
    strides: list[int],
    ranges: list[tuple[float, float]],
    duration_edges: list[float],
    row: dict[str, str],
) -> list[dict]:
    if not labels:
        return []

    gt_cls = np.asarray([cid for cid, _center, _width in labels], dtype=np.int64)
    gt_center = np.asarray([center for _cid, center, _width in labels], dtype=np.float64) * float(input_length)
    gt_width = np.asarray([width for _cid, _center, width in labels], dtype=np.float64) * float(input_length)
    gt_left = gt_center - gt_width / 2.0
    gt_right = gt_center + gt_width / 2.0

    candidate_counts = np.zeros((len(labels), len(strides)), dtype=np.int64)
    assigned_counts = np.zeros((len(labels), len(strides)), dtype=np.int64)
    assigned_center_quality_sum = np.zeros((len(labels), len(strides)), dtype=np.float64)

    for level_idx, (stride, (lo, hi)) in enumerate(zip(strides, ranges)):
        length = int(np.ceil(float(input_length) / float(stride)))
        coords = (np.arange(length, dtype=np.float64) + 0.5) * float(stride)
        l_dist = coords[:, None] - gt_left[None, :]
        r_dist = gt_right[None, :] - coords[:, None]
        inside = (l_dist > 0.0) & (r_dist > 0.0)
        max_dist = np.maximum(l_dist, r_dist)
        candidate = inside & (max_dist >= float(lo)) & (max_dist <= float(hi))
        candidate_counts[:, level_idx] = candidate.sum(axis=0)

        areas = np.broadcast_to(gt_width[None, :], candidate.shape).copy()
        areas[~candidate] = np.inf
        best_gt = np.argmin(areas, axis=1)
        best_area = areas[np.arange(areas.shape[0]), best_gt]
        assigned_locations = np.flatnonzero(np.isfinite(best_area))
        for location_idx in assigned_locations:
            gt_idx = int(best_gt[location_idx])
            assigned_counts[gt_idx, level_idx] += 1
            left = float(l_dist[location_idx, gt_idx])
            right = float(r_dist[location_idx, gt_idx])
            assigned_center_quality_sum[gt_idx, level_idx] += min(left, right) / max(left, right)

    events = []
    for idx, (cid, center_norm, width_norm) in enumerate(labels):
        width_samples = float(width_norm) * float(input_length)
        class_name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
        candidate_total = int(candidate_counts[idx].sum())
        assigned_total = int(assigned_counts[idx].sum())
        assigned_quality_sum = float(assigned_center_quality_sum[idx].sum())
        events.append(
            {
                "split": row.get("split", ""),
                "source_kind": row.get("source_kind", ""),
                "row_id": row.get("row_id", ""),
                "label_path": row.get("label_path", ""),
                "class_id": int(cid),
                "class_name": class_name,
                "center_norm": float(center_norm),
                "width_norm": float(width_norm),
                "width_samples": width_samples,
                "duration_bin": _duration_bin(width_samples, duration_edges),
                "candidate_positive_points": candidate_total,
                "assigned_positive_points": assigned_total,
                "assignment_retention": (
                    float(assigned_total) / float(candidate_total) if candidate_total else 0.0
                ),
                "overlap_displaced_positive_points": candidate_total - assigned_total,
                "assigned_center_quality_mean": (
                    assigned_quality_sum / float(assigned_total) if assigned_total else 0.0
                ),
                "candidate_positive_points_by_level": {
                    str(level): int(candidate_counts[idx, level]) for level in range(len(strides))
                },
                "assigned_positive_points_by_level": {
                    str(level): int(assigned_counts[idx, level]) for level in range(len(strides))
                },
                "zero_candidate_positive": candidate_total == 0,
                "zero_assigned_positive": assigned_total == 0,
            }
        )
    return events


def _summarize_events(events: list[dict], group_keys: tuple[str, ...], n_levels: int) -> dict:
    out: dict[str, dict] = {}
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for event in events:
        groups[tuple(str(event.get(key, "")) for key in group_keys)].append(event)

    for key, rows in sorted(groups.items()):
        values = np.asarray([row["width_samples"] for row in rows], dtype=np.float64)
        candidate = np.asarray([row["candidate_positive_points"] for row in rows], dtype=np.float64)
        assigned = np.asarray([row["assigned_positive_points"] for row in rows], dtype=np.float64)
        retention = np.asarray([row["assignment_retention"] for row in rows], dtype=np.float64)
        displaced = np.asarray([row["overlap_displaced_positive_points"] for row in rows], dtype=np.float64)
        center_quality = np.asarray([row["assigned_center_quality_mean"] for row in rows], dtype=np.float64)
        assigned_level_counts = {str(idx): 0 for idx in range(n_levels)}
        candidate_level_counts = {str(idx): 0 for idx in range(n_levels)}
        for row in rows:
            for level in range(n_levels):
                assigned_level_counts[str(level)] += int(row["assigned_positive_points_by_level"][str(level)])
                candidate_level_counts[str(level)] += int(row["candidate_positive_points_by_level"][str(level)])
        out["/".join(key)] = {
            "n": len(rows),
            "width_p25": float(np.quantile(values, 0.25)),
            "width_p50": float(np.quantile(values, 0.50)),
            "width_p75": float(np.quantile(values, 0.75)),
            "width_p95": float(np.quantile(values, 0.95)),
            "candidate_positive_p50": float(np.quantile(candidate, 0.50)),
            "candidate_positive_p05": float(np.quantile(candidate, 0.05)),
            "assigned_positive_p50": float(np.quantile(assigned, 0.50)),
            "assigned_positive_p05": float(np.quantile(assigned, 0.05)),
            "assignment_retention_p05": float(np.quantile(retention, 0.05)),
            "assignment_retention_p50": float(np.quantile(retention, 0.50)),
            "overlap_displaced_positive_p50": float(np.quantile(displaced, 0.50)),
            "assigned_center_quality_p05": float(np.quantile(center_quality, 0.05)),
            "assigned_center_quality_p50": float(np.quantile(center_quality, 0.50)),
            "zero_candidate_positive": int(sum(1 for row in rows if row["zero_candidate_positive"])),
            "zero_assigned_positive": int(sum(1 for row in rows if row["zero_assigned_positive"])),
            "candidate_positive_points_by_level": candidate_level_counts,
            "assigned_positive_points_by_level": assigned_level_counts,
        }
    return out


def inspect(
    root: Path,
    input_length: int,
    strides: list[int],
    range_multipliers: list[float] | None = None,
    splits: set[str] | None = None,
) -> dict:
    ranges = _default_ranges(strides, range_multipliers)
    manifest = _read_manifest(root)
    if splits:
        manifest = [row for row in manifest if row.get("split", "") in splits]
    raw_events = []
    for row in manifest:
        for cid, center, width in _read_labels(root / row["label_path"]):
            raw_events.append((row, cid, center, width))
    all_widths = np.asarray([width * float(input_length) for _row, _cid, _center, width in raw_events], dtype=np.float64)
    duration_edges = _duration_edges(all_widths)
    events = []
    for row in manifest:
        labels = _read_labels(root / row["label_path"])
        events.extend(_assign_row(labels, input_length, strides, ranges, duration_edges, row))

    by_split_class: dict[str, dict[str, dict]] = defaultdict(dict)
    for split in sorted({event["split"] for event in events}):
        split_events = [event for event in events if event["split"] == split]
        for class_name in sorted({event["class_name"] for event in split_events}):
            values = np.asarray(
                [event["width_samples"] for event in split_events if event["class_name"] == class_name],
                dtype=np.float64,
            )
            if values.size == 0:
                continue
            class_events = [event for event in split_events if event["class_name"] == class_name]
            assigned = np.asarray([event["assigned_positive_points"] for event in class_events], dtype=np.float64)
            candidate = np.asarray([event["candidate_positive_points"] for event in class_events], dtype=np.float64)
            retention = np.asarray([event["assignment_retention"] for event in class_events], dtype=np.float64)
            displaced = np.asarray([event["overlap_displaced_positive_points"] for event in class_events], dtype=np.float64)
            center_quality = np.asarray([event["assigned_center_quality_mean"] for event in class_events], dtype=np.float64)
            assigned_level_counts = {str(idx): 0 for idx in range(len(strides))}
            candidate_level_counts = {str(idx): 0 for idx in range(len(strides))}
            for event in class_events:
                for level in range(len(strides)):
                    assigned_level_counts[str(level)] += int(event["assigned_positive_points_by_level"][str(level)])
                    candidate_level_counts[str(level)] += int(event["candidate_positive_points_by_level"][str(level)])
            by_split_class[split][class_name] = {
                "n": int(values.size),
                "width_p25": float(np.quantile(values, 0.25)),
                "width_p50": float(np.quantile(values, 0.50)),
                "width_p75": float(np.quantile(values, 0.75)),
                "width_p95": float(np.quantile(values, 0.95)),
                "candidate_positive_p50": float(np.quantile(candidate, 0.50)),
                "candidate_positive_p05": float(np.quantile(candidate, 0.05)),
                "assigned_positive_p50": float(np.quantile(assigned, 0.50)),
                "assigned_positive_p05": float(np.quantile(assigned, 0.05)),
                "assignment_retention_p05": float(np.quantile(retention, 0.05)),
                "assignment_retention_p50": float(np.quantile(retention, 0.50)),
                "overlap_displaced_positive_p50": float(np.quantile(displaced, 0.50)),
                "assigned_center_quality_p05": float(np.quantile(center_quality, 0.05)),
                "assigned_center_quality_p50": float(np.quantile(center_quality, 0.50)),
                "zero_candidate_positive": int(sum(1 for event in class_events if event["zero_candidate_positive"])),
                "zero_assigned_positive": int(sum(1 for event in class_events if event["zero_assigned_positive"])),
                "candidate_positive_points_by_level": candidate_level_counts,
                "assigned_positive_points_by_level": assigned_level_counts,
                # Backward-compatible rough field: count events with assigned
                # positives on at most one level.
                "single_or_no_level_fraction": (
                    sum(
                        1
                        for event in class_events
                        if sum(
                            int(event["assigned_positive_points_by_level"][str(level)] > 0)
                            for level in range(len(strides))
                        )
                        <= 1
                    )
                    / float(values.size)
                ),
                "eligible_level_counts": {
                    str(level): sum(
                        1
                        for event in class_events
                        if int(event["candidate_positive_points_by_level"][str(level)]) > 0
                    )
                    for level in range(len(strides))
                },
            }
    return {
        "root": str(root),
        "input_length": int(input_length),
        "strides": strides,
        "regress_ranges": ranges,
        "range_multipliers": range_multipliers,
        "splits": sorted(splits) if splits else None,
        "events": len(events),
        "duration_quartile_edges": duration_edges,
        "by_split_class": dict(by_split_class),
        "by_split_duration": _summarize_events(events, ("split", "duration_bin"), len(strides)),
        "by_duration_class": _summarize_events(events, ("duration_bin", "class_name"), len(strides)),
        "zero_candidate_positive": int(sum(1 for event in events if event["zero_candidate_positive"])),
        "zero_assigned_positive": int(sum(1 for event in events if event["zero_assigned_positive"])),
        "assignment_events": events,
        "recommendation": _recommend(ranges, all_widths),
    }


def _recommend(ranges: list[tuple[float, float]], widths: np.ndarray) -> str:
    if widths.size == 0:
        return "No events found."
    p75 = float(np.quantile(widths, 0.75))
    p95 = float(np.quantile(widths, 0.95))
    deepest_lo = ranges[-1][0]
    if p75 >= deepest_lo:
        return "Many events enter the deepest FCOS range; test wider/lower middle-range boundaries and inspect very-long AP."
    if p95 >= deepest_lo:
        return "Only the longest tail enters the deepest FCOS range; very-long AP should be tracked before changing ranges."
    return "Most events are covered by shallow/mid FCOS ranges; long-event weakness is likely not only range assignment."


def write_report(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "long_event_handling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# P2 Long-Event Handling Inspection",
        "",
        f"- events: {report['events']}",
        f"- strides: {report['strides']}",
        f"- regress_ranges: {report['regress_ranges']}",
        f"- recommendation: {report['recommendation']}",
        "",
        f"- zero candidate-positive GTs: {report['zero_candidate_positive']}",
        f"- zero assigned-positive GTs: {report['zero_assigned_positive']}",
        "",
        "| Split | Class | n | width p50 | width p95 | assigned p05 | assigned p50 | zero assigned | L0 pts | L1 pts | L2 pts |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, class_rows in report["by_split_class"].items():
        for class_name, row in class_rows.items():
            levels = row["assigned_positive_points_by_level"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        split,
                        class_name,
                        str(row["n"]),
                        f"{row['width_p50']:.1f}",
                        f"{row['width_p95']:.1f}",
                        f"{row['assigned_positive_p05']:.1f}",
                        f"{row['assigned_positive_p50']:.1f}",
                        str(row["zero_assigned_positive"]),
                        str(levels.get("0", 0)),
                        str(levels.get("1", 0)),
                        str(levels.get("2", 0)),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Duration Bins",
            "",
        "| Split/Duration | n | width p50 | assigned p05 | assigned p50 | retain p05/p50 | displaced p50 | center q p05/p50 | zero assigned | L0 pts | L1 pts | L2 pts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in report["by_split_duration"].items():
        levels = row["assigned_positive_points_by_level"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    str(row["n"]),
                    f"{row['width_p50']:.1f}",
                    f"{row['assigned_positive_p05']:.1f}",
                    f"{row['assigned_positive_p50']:.1f}",
                    f"{row['assignment_retention_p05']:.3f}/{row['assignment_retention_p50']:.3f}",
                    f"{row['overlap_displaced_positive_p50']:.1f}",
                    f"{row['assigned_center_quality_p05']:.3f}/{row['assigned_center_quality_p50']:.3f}",
                    str(row["zero_assigned_positive"]),
                    str(levels.get("0", 0)),
                    str(levels.get("1", 0)),
                    str(levels.get("2", 0)),
                ]
            )
            + " |"
        )
    (output_dir / "long_event_handling.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="datasets/interim/segmentation-at-any-hardware-cost/p2_c1_multimodal_dual_clean_candidate_v0")
    parser.add_argument("--input-length", type=int, default=16384)
    parser.add_argument("--strides", default="8,16,32")
    parser.add_argument("--range-multipliers", default=None)
    parser.add_argument(
        "--splits",
        default=None,
        help="Optional comma-separated split filter, for example 'test'.",
    )
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_long_event_inspection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strides = [int(item) for item in args.strides.split(",") if item.strip()]
    multipliers = (
        [float(item) for item in args.range_multipliers.split(",") if item.strip()]
        if args.range_multipliers
        else None
    )
    splits = {item.strip() for item in args.splits.split(",") if item.strip()} if args.splits else None
    report = inspect(Path(args.root), args.input_length, strides, multipliers, splits)
    write_report(report, Path(args.output_dir))
    print(json.dumps({"status": "ok", "events": report["events"], "recommendation": report["recommendation"]}, indent=2))


if __name__ == "__main__":
    main()
