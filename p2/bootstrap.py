"""Workspace location helpers for scripts that reuse installed P1 modules."""

from __future__ import annotations

import pathlib


def p2_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def workspace_root() -> pathlib.Path:
    return p2_root().parent


def p1_root() -> pathlib.Path:
    return workspace_root() / "SMI_Detection_CNN_transformers"


def ensure_p1_on_path() -> pathlib.Path:
    """Validate that the editable ``detseg`` package is installed.

    The historical implementation modified ``sys.path`` to import a sibling
    checkout. The shared workspace environment now installs every project
    editable, so path injection is intentionally forbidden.
    """
    import detseg  # noqa: F401,WPS433

    root = p1_root()
    return root
