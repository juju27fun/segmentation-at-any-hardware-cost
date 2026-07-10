from scripts.training.train_p2_detection import _is_background_row


def test_background_sampling_includes_augmented_background_rows() -> None:
    assert _is_background_row({"source_kind": "background"})
    assert _is_background_row({"source_kind": "background_augmented"})
    assert not _is_background_row({"source_kind": "particle"})
    assert not _is_background_row({"source_kind": "particle_augmented"})
