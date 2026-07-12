from __future__ import annotations

import ast
from pathlib import Path


def test_paper_handoff_contains_required_sections_and_no_training_imports() -> None:
    path = Path(__file__).resolve().parents[1] / "p2/paper_handoff.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    imports = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert "scripts.training.train_p2_detection" not in imports
    for required in ("P2 Methods Draft", "P2 Results Draft", "P2 Discussion Draft", "P2 Limitations Draft", "P2 Root-Cause Decision"):
        assert required in text
    assert "all corrected external-background evaluations passed" in text
    assert "new preregistered study" in text
