#!/usr/bin/env python3
"""Aggregate P2 run JSON files into summary.csv and leaderboard.md."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SUMMARY_FIELDS = [
    "rank",
    "run_tag",
    "channels_label",
    "epochs",
    "background_sample_weight",
    "class_weights",
    "class_weights_spec",
    "lambda_scale_ord",
    "scale_ord_margin",
    "event_aux_enabled",
    "event_aux_weight",
    "event_aux_score_mode",
    "event_aux_gate_threshold",
    "event_class_aux_enabled",
    "event_class_aux_weight",
    "event_class_aux_score_mode",
    "event_ordinal_aux_enabled",
    "event_ordinal_aux_weight",
    "params",
    "best_val_mAP@0.5",
    "test_mAP@0.3",
    "test_mAP@0.5",
    "test_mAP@0.7",
    "test_event_AP@0.5",
    "test_background_fp_rate",
    "total_training_time_sec",
]


def _channels_label(run: dict) -> str:
    channels = run.get("channels") or []
    if channels == ["signal"]:
        return "raw"
    if len(channels) > 4:
        return f"full_{len(channels)}ch"
    return "+".join(channels)


def _load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["channels_label"] = _channels_label(run)
        runs.append(run)
    return runs


def _write_summary(output_dir: Path, runs: list[dict]) -> None:
    rows = []
    for rank, run in enumerate(runs, start=1):
        row = {field: run.get(field) for field in SUMMARY_FIELDS}
        row["rank"] = rank
        rows.append(row)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_leaderboard(output_dir: Path, runs: list[dict]) -> None:
    lines = [
        "# P2 Detection Leaderboard",
        "",
        f"Runs: {len(runs)}",
        "",
        "Sorted by `test_mAP@0.5` descending.",
        "",
        "| Rank | Run | Channels | Epochs | Aux | Class aux | Ord aux | Scale ord | Class weights | mAP@0.5 | Event AP@0.5 | Background FPR | Params | Time (s) |",
        "|---:|---|---|---:|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, run in enumerate(runs, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    str(run.get("run_tag", "")),
                    str(run.get("channels_label", "")),
                    str(run.get("epochs", "")),
                    (
                        f"w={_fmt(run.get('event_aux_weight'))}/{run.get('event_aux_score_mode', 'none')}"
                        f"/g={_fmt(run.get('event_aux_gate_threshold'))}"
                        if run.get("event_aux_enabled")
                        else "-"
                    ),
                    (
                        f"w={_fmt(run.get('event_class_aux_weight'))}/{run.get('event_class_aux_score_mode', 'none')}"
                        if run.get("event_class_aux_enabled")
                        else "-"
                    ),
                    (
                        f"w={_fmt(run.get('event_ordinal_aux_weight'))}"
                        if run.get("event_ordinal_aux_enabled")
                        else "-"
                    ),
                    (
                        "w="
                        f"{_fmt(run.get('lambda_scale_ord'))}"
                        f"/m={_fmt(run.get('scale_ord_margin'))}"
                        f"/cw={run.get('scale_ord_class_weights_spec') or 'none'}"
                        if run.get("lambda_scale_ord")
                        else "-"
                    ),
                    str(run.get("class_weights_spec") or "-"),
                    _fmt(run.get("test_mAP@0.5")),
                    _fmt(run.get("test_event_AP@0.5")),
                    _fmt(run.get("test_background_fp_rate")),
                    str(run.get("params", "")),
                    _fmt(run.get("total_training_time_sec"), digits=1),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        "Note: short P2 runs are plumbing/early-comparison runs, not final proof metrics."
    )
    (output_dir / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(output_dir: Path) -> list[dict]:
    runs_dir = output_dir / "runs"
    runs = _load_runs(runs_dir)
    runs.sort(key=lambda row: float(row.get("test_mAP@0.5", -1.0)), reverse=True)
    _write_summary(output_dir, runs)
    _write_leaderboard(output_dir, runs)
    return runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = aggregate(Path(args.output_dir))
    print(json.dumps({"status": "ok", "runs": len(runs)}, indent=2))


if __name__ == "__main__":
    main()
