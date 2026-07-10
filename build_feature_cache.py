#!/usr/bin/env python3
"""Build the P2 multimodal feature cache.

Compatibility CLI for the reusable implementation in ``P2.p2.cache``.
"""

from __future__ import annotations

import argparse

from P2.p2.cache import build_cache
from P2.p2.features import FeatureConfig, RunningStats, compute_features

__all__ = ["FeatureConfig", "RunningStats", "build_cache", "compute_features"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Source P1 YOLO dataset root.")
    parser.add_argument("--output", required=True, help="Output P2 feature-cache root.")
    parser.add_argument("--config", default=None, help="Optional P2 YAML config.")
    parser.add_argument("--background-source", default=None, help="Optional directory containing background/noise .npy files.")
    parser.add_argument("--background-fraction", type=float, default=0.20)
    parser.add_argument("--max-per-split", type=int, default=None, help="Optional bounded source sample count per split for smoke caches.")
    parser.add_argument("--visual-audit-samples", type=int, default=12)
    parser.add_argument(
        "--augmentation-config",
        default=None,
        help="Optional JSON/YAML raw-signal augmentation config. Applied to train split only.",
    )
    parser.add_argument(
        "--augmentation-variants-per-sample",
        type=int,
        default=0,
        help="Number of augmented train variants to generate per source row.",
    )
    parser.add_argument("--augmentation-seed", type=int, default=42)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    build_cache(parse_args())


if __name__ == "__main__":
    main()
