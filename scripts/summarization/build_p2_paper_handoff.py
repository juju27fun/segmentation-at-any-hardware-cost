#!/usr/bin/env python3
"""Reject the superseded 2026-07-12 P2 paper-handoff workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from p2.paper_handoff import SUPERSEDED_MESSAGE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--factorial-dir", type=Path, required=True)
    parser.add_argument("--gate-a-dir", type=Path, required=True)
    parser.add_argument("--paper-summary", type=Path, required=True)
    parser.add_argument("--writing-freeze", type=Path)
    parser.parse_args()
    parser.error(SUPERSEDED_MESSAGE)


if __name__ == "__main__":
    main()
