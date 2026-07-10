#!/usr/bin/env python3
"""Build DCR crop datasets from cached P2 features and detector proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from P2.p2.dcr import build_dcr_split, save_dcr_split, write_dcr_split_sharded


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir)
    run = _load_json(Path(args.run_json))
    run_tag = str(run["run_tag"])
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(args.run_json).parent.parent
    checkpoint = checkpoint_dir / f"{run_tag}_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    audit = {
        "run_tag": run_tag,
        "checkpoint": str(checkpoint),
        "splits": {},
    }
    for split in args.splits:
        if args.single_file:
            split_data = build_dcr_split(
                run=run,
                checkpoint_path=checkpoint,
                split=split,
                min_score=args.min_score,
                batch_size=args.batch_size,
                context=args.context,
                crop_len=args.crop_len,
                max_proposals=args.max_proposals,
                include_gt_crops=args.include_gt_crops,
            )
            save_dcr_split(
                split_data,
                output_dir / f"{split}_dcr.npz",
                output_dir / f"{split}_dcr_examples.csv",
            )
            audit["splits"][split] = split_data["audit"]
        else:
            audit["splits"][split] = write_dcr_split_sharded(
                run=run,
                checkpoint_path=checkpoint,
                split=split,
                output_dir=output_dir,
                min_score=args.min_score,
                batch_size=args.batch_size,
                context=args.context,
                crop_len=args.crop_len,
                shard_size=args.shard_size,
                max_proposals=args.max_proposals,
                include_gt_crops=args.include_gt_crops,
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dcr_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default="P2/results/p2_dcr_tuning/dataset")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--context", type=float, default=1.5)
    parser.add_argument("--crop-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-proposals", type=int, default=None)
    parser.add_argument("--include-gt-crops", action="store_true")
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument("--single-file", action="store_true")
    return parser.parse_args()


def main() -> None:
    build(parse_args())


if __name__ == "__main__":
    main()
