#!/usr/bin/env python3
"""Audit why P2 ground-truth events fail after FCOS decode/scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from P2.p2.diagnostics import choose_run_threshold
from P2.p2.post_decode_audit import audit_run, write_audit_artifacts


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    run_path = Path(args.run_json)
    run = _load_json(run_path)
    run_tag = str(run["run_tag"])
    calibrated = (
        _load_json(Path(args.calibrated_thresholds))
        if args.calibrated_thresholds and Path(args.calibrated_thresholds).is_file()
        else []
    )
    if args.threshold_source == "calibrated":
        threshold, threshold_source = choose_run_threshold(
            run,
            run_tag,
            "calibrated",
            calibrated_reports=calibrated,
        )
    else:
        threshold, threshold_source = float(args.threshold), "manual"
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else output_dir
    checkpoint = checkpoint_dir / f"{run_tag}_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    report = audit_run(
        run=run,
        checkpoint_path=checkpoint,
        split=args.split,
        threshold=threshold,
        low_score=args.low_score,
        batch_size=args.batch_size,
        nms_iou=args.nms_iou,
        topk_per_level=args.topk_per_level,
        max_per_signal=args.max_per_signal,
        event_aux_score_mode_override=args.event_aux_score_mode_override,
        event_aux_gate_threshold_override=args.event_aux_gate_threshold_override,
        duration_edges=tuple(float(item) for item in args.duration_edges.split(",") if item.strip()),
    )
    report["threshold_source"] = threshold_source
    paths = write_audit_artifacts(report, output_dir, suffix=args.artifact_suffix)
    return {"status": "ok", "run_tag": run_tag, "split": args.split, "paths": paths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--run-json", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--threshold-source", choices=["calibrated", "manual"], default="calibrated")
    parser.add_argument("--calibrated-thresholds", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--low-score", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--topk-per-level", type=int, default=200)
    parser.add_argument("--max-per-signal", type=int, default=100)
    parser.add_argument("--duration-edges", default="1000,1500,2000")
    parser.add_argument(
        "--event-aux-score-mode-override",
        choices=["none", "product", "sqrt_product", "gate"],
        default=None,
    )
    parser.add_argument("--event-aux-gate-threshold-override", type=float, default=None)
    parser.add_argument("--artifact-suffix", default="")
    return parser.parse_args()


def main() -> None:
    print(json.dumps(audit(parse_args()), indent=2))


if __name__ == "__main__":
    main()
