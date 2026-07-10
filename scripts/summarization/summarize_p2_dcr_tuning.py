#!/usr/bin/env python3
"""Summarize P2 DCR refinement diagnostics against existing P2 baselines."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(diagnostic: dict, key: str):
    if key == "known_mAP@0.5":
        return ((diagnostic.get("known_map") or {}).get("mAP@0.5"))
    if key == "event_recall@0.5":
        return ((diagnostic.get("threshold_metrics") or {}).get("event_recall@0.5"))
    if key == "background_fpr":
        return diagnostic.get("background_fpr")
    if key == "known_cls_errors":
        return (((diagnostic.get("tide") or {}).get("counts") or {}).get("cls"))
    if key == "very_long_mAP@0.5":
        rows = (((diagnostic.get("scale_metrics") or {}).get("by_duration") or {}).get("bins") or [])
        for row in rows:
            if row.get("label") == "very_long":
                return row.get("mAP@0.5")
    return None


def _seed_gap(rows: list[dict]) -> float | None:
    values = [float(row["known_mAP@0.5"]) for row in rows if row.get("known_mAP@0.5") is not None]
    return max(values) - min(values) if len(values) > 1 else None


def _candidate_name(run_tag: str) -> str:
    if "_dcr_" in run_tag:
        return run_tag.split("_dcr_", 1)[1]
    if "event_gate_w010_product" in run_tag:
        return "w010_product"
    if "stageA_" in run_tag:
        return run_tag.rsplit("stageA_", 1)[-1]
    if "full_plain" in run_tag:
        return "full_plain"
    return run_tag


def _architecture_name(candidate: str) -> str:
    """Collapse validation-selected thresholds into the underlying DCR design."""
    match = re.match(
        r"(?P<architecture>.+?)_ev[0-9p]+_cls[0-9p]+_m[0-9p]+_[A-Za-z0-9_]+$",
        str(candidate),
    )
    return match.group("architecture") if match else str(candidate)


def _read_diagnostics(paths: list[Path], source: str) -> list[dict]:
    rows = []
    for path in paths:
        diag = _load_json(path)
        run_tag = str(diag.get("run_tag", path.stem))
        row = {
            "source": source,
            "candidate": _candidate_name(run_tag),
            "run_tag": run_tag,
            "seed": _parse_seed(run_tag),
            "diagnostic": str(path),
        }
        for key in (
            "known_mAP@0.5",
            "event_recall@0.5",
            "background_fpr",
            "known_cls_errors",
            "very_long_mAP@0.5",
        ):
            value = _metric(diag, key)
            row[key] = None if value is None else float(value)
        rows.append(row)
    return rows


def _parse_seed(run_tag: str) -> int | None:
    match = re.search(r"_s(?P<seed>\d+)", run_tag)
    return int(match.group("seed")) if match else None


def _expected_seed_values(spec: str | None) -> list[int]:
    if not spec:
        return []
    return [int(item) for item in re.split(r"[,\s]+", str(spec).strip()) if item]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _summarize_group(
    *,
    source: str,
    candidate: str,
    group: list[dict],
    expected_seeds: list[int],
    max_background_fpr: float,
) -> dict:
    seeds = sorted({int(row["seed"]) for row in group if row.get("seed") is not None})
    out = {
        "source": source,
        "candidate": candidate,
        "runs": len(group),
        "seeds": seeds,
        "expected_seeds": expected_seeds,
        "missing_seeds": [seed for seed in expected_seeds if seed not in seeds],
    }
    for key in (
        "known_mAP@0.5",
        "event_recall@0.5",
        "background_fpr",
        "known_cls_errors",
        "very_long_mAP@0.5",
    ):
        values = [float(row[key]) for row in group if row.get(key) is not None]
        out[f"{key}_mean"] = _mean(values)
        out[f"{key}_min"] = min(values) if values else None
        out[f"{key}_max"] = max(values) if values else None
    out["seed_gap_known_mAP@0.5"] = _seed_gap(group)
    out["max_background_fpr"] = float(max_background_fpr)
    out["promote"] = _promote(out)
    return out


def _sort_aggregate(rows: list[dict]) -> list[dict]:
    rows.sort(
        key=lambda row: (
            row.get("promote") is not True,
            -(row.get("known_mAP@0.5_mean") or 0.0),
            row.get("known_cls_errors_mean") or 10**9,
        )
    )
    return rows


def summarize(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    expected_seeds = _expected_seed_values(args.expected_seeds)
    max_background_fpr = float(args.max_background_fpr)
    paths = list((output_dir / "diagnostics").glob("diagnostics_*_test.json"))
    rows = _read_diagnostics(sorted(paths), "dcr")
    for extra in args.extra_diagnostics:
        rows.extend(_read_diagnostics(sorted(Path(extra).glob("diagnostics_*_test.json")), Path(extra).name))
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["source"], row["candidate"]), []).append(row)
    aggregate = []
    for (source, candidate), group in sorted(groups.items()):
        aggregate.append(
            _summarize_group(
                source=source,
                candidate=candidate,
                group=group,
                expected_seeds=[],
                max_background_fpr=max_background_fpr,
            )
        )

    architecture_groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        architecture = _architecture_name(str(row["candidate"]))
        architecture_groups.setdefault((row["source"], architecture), []).append(row)
    by_architecture = []
    for (source, architecture), group in sorted(architecture_groups.items()):
        by_architecture.append(
            _summarize_group(
                source=source,
                candidate=architecture,
                group=group,
                expected_seeds=expected_seeds if source == "dcr" else [],
                max_background_fpr=max_background_fpr,
            )
        )

    report = {
        "status": "ok" if rows else "missing",
        "max_background_fpr": max_background_fpr,
        "expected_seeds": expected_seeds,
        "per_run": rows,
        "by_candidate": _sort_aggregate(aggregate),
        "by_architecture": _sort_aggregate(by_architecture),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "p2_dcr_tuning_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_csv(output_dir / "p2_dcr_tuning_summary.csv", aggregate)
    _write_csv(output_dir / "p2_dcr_tuning_summary_architecture.csv", by_architecture)
    _write_markdown(output_dir / "p2_dcr_tuning_summary.md", report)
    print(json.dumps(report, indent=2))
    return report


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(rows[0].keys()) if rows else ["source", "candidate"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return "" if value is None else str(value)


def _write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# P2 DCR Tuning Summary",
        "",
        f"- status: {report['status']}",
        f"- max_background_fpr: {report['max_background_fpr']}",
        f"- expected_seeds: {report['expected_seeds']}",
        "",
        "## Architecture Candidates",
        "",
        "| Source | Candidate | Runs | Seeds | Missing | Promote | mAP | Recall | FPR max | Class errors | Very-long mAP | Seed gap |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("by_architecture", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("source", "")),
                    str(row.get("candidate", "")),
                    str(row.get("runs", "")),
                    str(row.get("seeds", [])),
                    str(row.get("missing_seeds", [])),
                    str(row.get("promote", "")),
                    _format_value(row.get("known_mAP@0.5_mean")),
                    _format_value(row.get("event_recall@0.5_mean")),
                    _format_value(row.get("background_fpr_max")),
                    _format_value(row.get("known_cls_errors_mean")),
                    _format_value(row.get("very_long_mAP@0.5_mean")),
                    _format_value(row.get("seed_gap_known_mAP@0.5")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _promote(row: dict) -> bool:
    if row.get("missing_seeds"):
        return False
    return (
        (row.get("known_mAP@0.5_mean") or 0.0) >= 0.42
        and (row.get("event_recall@0.5_mean") or 0.0) >= 0.62
        and (row.get("background_fpr_mean") or 1.0) <= 0.05
        and (row.get("background_fpr_max") or 1.0) <= float(row.get("max_background_fpr", 0.05))
        and (row.get("known_cls_errors_mean") or 10**9) <= 205
        and (row.get("very_long_mAP@0.5_mean") or 0.0) >= 0.04
        and (row.get("seed_gap_known_mAP@0.5") or 0.0) <= 0.10
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_dcr_tuning")
    parser.add_argument("--expected-seeds", default="")
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument(
        "--extra-diagnostics",
        nargs="*",
        default=[
            "artifacts/segmentation-at-any-hardware-cost/p2_event_gate_tuning/diagnostics",
            "artifacts/segmentation-at-any-hardware-cost/p2_class_disambiguation_tuning/diagnostics",
            "artifacts/segmentation-at-any-hardware-cost/p2_hard_c1_ablation/diagnostics",
        ],
    )
    return parser.parse_args()


def main() -> None:
    summarize(parse_args())


if __name__ == "__main__":
    main()
