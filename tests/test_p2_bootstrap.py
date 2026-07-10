from p2.bootstrap import ensure_p1_on_path, p1_root, p2_root, workspace_root


def test_workspace_roots_resolve_expected_siblings():
    assert p2_root().name == "segmentation-at-any-hardware-cost"
    assert workspace_root() == p2_root().parent
    assert p1_root() == workspace_root() / "SMI_Detection_CNN_transformers"


def test_ensure_p1_on_path_returns_p1_root():
    assert ensure_p1_on_path() == p1_root()
