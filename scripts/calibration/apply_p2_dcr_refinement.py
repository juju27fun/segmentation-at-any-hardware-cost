#!/usr/bin/env python3
"""Apply a trained P2 DCR classifier to detector proposals and evaluate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.calibration import choose_threshold, metrics_at
from p2.dcr import collect_refined_predictions, evaluate_refined_report
from p2.diagnostics import write_diagnostic_artifacts


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def apply(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    if args.split == "test" and not args.calibrate_on_val and args.output_threshold is None:
        raise ValueError("--split test requires --calibrate-on-val or an explicit --output-threshold")
    run = _load_json(Path(args.run_json))
    run_tag = str(run["run_tag"])
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(args.run_json).parent.parent
    checkpoint = checkpoint_dir / f"{run_tag}_best.pth"
    threshold = float(args.output_threshold) if args.output_threshold is not None else 0.0
    event_threshold = float(args.background_threshold)
    calibration = None
    if args.calibrate_on_val:
        candidates = []
        event_thresholds = (
            _threshold_values(args.event_thresholds)
            if args.event_thresholds is not None
            else [event_threshold]
        )
        for candidate_event_threshold in event_thresholds:
            val_collected, val_meta = collect_refined_predictions(
                run=run,
                checkpoint_path=checkpoint,
                dcr_checkpoint=Path(args.dcr_checkpoint),
                split="val",
                min_score=args.min_score,
                batch_size=args.batch_size,
                context=args.context,
                crop_len=args.crop_len,
                background_threshold=candidate_event_threshold,
                class_conf_threshold=args.class_conf_threshold,
                class_margin=args.class_margin,
                fusion_mode=args.fusion_mode,
                nms_iou=args.nms_iou,
            )
            sweep = [metrics_at(val_collected, value) for value in _threshold_values(args.thresholds)]
            chosen, status = choose_threshold(sweep, args.max_background_fpr)
            candidates.append(
                {
                    "event_threshold": candidate_event_threshold,
                    "status": status,
                    "chosen": chosen,
                    "val_dcr": val_meta,
                    "val_sweep": sweep,
                }
            )
        feasible = [row for row in candidates if row["status"] == "fpr_constrained"]
        pool = feasible or candidates
        selected = max(
            pool,
            key=lambda row: (
                float(row["chosen"].get("event_recall@0.5", 0.0)),
                float(row["chosen"].get("known_mAP@0.5", 0.0)),
                -float(row["chosen"].get("background_fpr") or 1.0),
            ),
        )
        event_threshold = float(selected["event_threshold"])
        threshold = float(selected["chosen"]["threshold"])
        calibration = {
            "status": selected["status"],
            "chosen_event_threshold": event_threshold,
            "chosen_threshold": threshold,
            "val_at_threshold": selected["chosen"],
            "val_dcr": selected["val_dcr"],
            "event_threshold_candidates": candidates,
        }
    collected, meta = collect_refined_predictions(
        run=run,
        checkpoint_path=checkpoint,
        dcr_checkpoint=Path(args.dcr_checkpoint),
        split=args.split,
        min_score=args.min_score,
        batch_size=args.batch_size,
        context=args.context,
        crop_len=args.crop_len,
        background_threshold=event_threshold,
        class_conf_threshold=args.class_conf_threshold,
        class_margin=args.class_margin,
        fusion_mode=args.fusion_mode,
        nms_iou=args.nms_iou,
    )
    variant = str(args.variant_label).strip()
    variant_part = f"{variant}_" if variant else ""
    tag = (
        f"{run_tag}_dcr_{variant_part}ev{event_threshold:.2f}"
        f"_cls{args.class_conf_threshold:.2f}_m{args.class_margin:.2f}_{args.fusion_mode}"
    ).replace(".", "p")
    report = evaluate_refined_report(
        run=run,
        run_tag=tag,
        split=args.split,
        collected=collected,
        threshold=threshold,
    )
    report["dcr"] = meta
    if calibration is not None:
        report["dcr_calibration"] = calibration
    paths = write_diagnostic_artifacts(report, output_dir)
    summary = {
        "status": "ok",
        "run_tag": tag,
        "threshold": threshold,
        "event_threshold": event_threshold,
        "calibrated": calibration is not None,
        "paths": paths,
        "dcr": meta,
        "calibration": calibration,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _threshold_values(spec: str) -> list[float]:
    values = [float(item) for item in str(spec).split(",") if item.strip()]
    if not values:
        raise ValueError("--thresholds must contain at least one value")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--dcr-checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/segmentation-at-any-hardware-cost/p2_dcr_tuning")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--output-threshold", type=float, default=None)
    parser.add_argument("--calibrate-on-val", action="store_true")
    parser.add_argument("--thresholds", default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50")
    parser.add_argument(
        "--event-thresholds",
        default=None,
        help=(
            "Comma-separated eventness thresholds to sweep during validation calibration. "
            "Defaults to the single value from --background-threshold."
        ),
    )
    parser.add_argument("--max-background-fpr", type=float, default=0.05)
    parser.add_argument("--context", type=float, default=1.5)
    parser.add_argument("--crop-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--background-threshold",
        type=float,
        default=0.50,
        help="Deprecated name for eventness threshold; suppress when p_event is below this value.",
    )
    parser.add_argument("--class-conf-threshold", type=float, default=0.60)
    parser.add_argument("--class-margin", type=float, default=0.20)
    parser.add_argument("--fusion-mode", choices=["none", "product", "sqrt_product"], default="sqrt_product")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--variant-label", default="")
    return parser.parse_args()


def main() -> None:
    apply(parse_args())


if __name__ == "__main__":
    main()
