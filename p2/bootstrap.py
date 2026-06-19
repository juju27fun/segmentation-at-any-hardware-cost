"""Path bootstrap helpers for P2 scripts that reuse P1 modules."""

from __future__ import annotations

import pathlib
import sys


def p2_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def workspace_root() -> pathlib.Path:
    return p2_root().parent


def p1_root() -> pathlib.Path:
    return workspace_root() / "P1"


def ensure_p1_on_path() -> pathlib.Path:
    root = p1_root()
    text = str(root)
    if text not in sys.path:
        sys.path.insert(0, text)
    return root
