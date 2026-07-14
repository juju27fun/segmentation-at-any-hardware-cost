from __future__ import annotations

import pytest

from p2.paper_handoff import SUPERSEDED_MESSAGE, build_paper_tables


def test_paper_handoff_fails_closed_after_background_identity_correction() -> None:
    with pytest.raises(RuntimeError, match="scientifically superseded"):
        build_paper_tables()
    assert "305-row stress manifest overlaps" in SUPERSEDED_MESSAGE
    assert "build_p2_corrected_publication_freeze.py" in SUPERSEDED_MESSAGE
