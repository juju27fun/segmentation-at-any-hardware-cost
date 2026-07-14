"""Fail-closed compatibility surface for the superseded P2 paper handoff.

The 2026-07-12 handoff treated a cache-internal noise pool as external data.
Its source snapshot remains in the frozen artifact for historical reproduction,
but current code must not regenerate or promote those outputs.
"""

from __future__ import annotations

from typing import NoReturn


SUPERSEDED_MESSAGE = (
    "The 2026-07-12 P2 paper-handoff workflow is scientifically superseded: "
    "the 305-row stress manifest overlaps cache train/validation/test data. "
    "Use scripts/summarization/build_p2_corrected_publication_freeze.py and "
    "scripts/summarization/build_p2_manuscript_assets.py."
)


def _superseded() -> NoReturn:
    raise RuntimeError(SUPERSEDED_MESSAGE)


def build_paper_tables(*args: object, **kwargs: object) -> NoReturn:
    _superseded()


def write_paper_figures(*args: object, **kwargs: object) -> NoReturn:
    _superseded()


def write_manuscript(*args: object, **kwargs: object) -> NoReturn:
    _superseded()


def write_root_cause_decision(*args: object, **kwargs: object) -> NoReturn:
    _superseded()
