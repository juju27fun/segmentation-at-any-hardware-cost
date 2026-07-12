from pathlib import Path

from p2.bootstrap import ensure_p1_on_path, p1_root, p2_root, workspace_root


def test_workspace_roots_resolve_expected_siblings():
    assert p2_root().name == "segmentation-at-any-hardware-cost"
    assert workspace_root() == p2_root().parent
    assert p1_root() == workspace_root() / "SMI_Detection_CNN_transformers"


def test_ensure_p1_on_path_returns_p1_root():
    assert ensure_p1_on_path() == p1_root()


def test_experiment_launchers_do_not_inject_python_paths():
    for path in Path("scripts/experiments").glob("*.sh"):
        assert "PYTHONPATH" not in path.read_text(encoding="utf-8"), path
