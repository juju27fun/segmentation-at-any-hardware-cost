#!/usr/bin/env python3
"""Build P2-only publication figures and deterministic study schemas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from p2.manuscript_assets import build_manuscript_assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-schema-render", action="store_true")
    parser.add_argument("--dot-binary", default="dot")
    args = parser.parse_args()
    result = build_manuscript_assets(
        args.freeze_dir,
        args.output_dir,
        render_graphviz=not args.skip_schema_render,
        dot_binary=args.dot_binary,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
