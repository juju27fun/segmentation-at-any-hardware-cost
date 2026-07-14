#!/usr/bin/env python3
"""Build a corrected P2 freeze after the background-identity audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.publication_correction import build_corrected_freeze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-freeze", type=Path, required=True)
    parser.add_argument("--corrected-audit", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--noise-root", type=Path, required=True)
    parser.add_argument("--product-calibration", type=Path, required=True)
    parser.add_argument("--raw-calibration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build_corrected_freeze(**vars(args))
    print(json.dumps(report["correction"], indent=2))


if __name__ == "__main__":
    main()
