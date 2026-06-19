from pathlib import Path

import numpy as np
import torch

from P2.p2.dataset import load_label_file
from P2.p2.features import FeatureConfig, compute_features


def test_compute_features_shape_and_finite():
    rng = np.random.default_rng(123)
    signal = rng.normal(0.0, 1.0, 1024).astype(np.float32)
    cfg = FeatureConfig(input_length=1024, stft_n_fft=128, stft_hop_length=32)

    features, names = compute_features(signal, cfg)

    assert features.shape == (12, 1024)
    assert len(names) == 12
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_ambiguous_label_is_marked_for_class_ignore(tmp_path: Path):
    label_path = tmp_path / "sample.txt"
    label_path.write_text("3 0.5 0.1\n1 0.25 0.2\n", encoding="utf-8")

    labels = load_label_file(label_path, ambiguous_class_id=3, ambiguous_mode="mark_ignore")

    assert labels.shape == (2, 4)
    assert torch.equal(labels[0], torch.tensor([-1.0, 0.5, 0.1, 0.0]))
    assert torch.equal(labels[1], torch.tensor([1.0, 0.25, 0.2, 1.0]))


def test_ambiguous_label_modes_drop_and_keep(tmp_path: Path):
    label_path = tmp_path / "sample.txt"
    label_path.write_text("3 0.5 0.1\n1 0.25 0.2\n", encoding="utf-8")

    dropped = load_label_file(label_path, ambiguous_class_id=3, ambiguous_mode="drop")
    kept = load_label_file(label_path, ambiguous_class_id=3, ambiguous_mode="keep")

    assert dropped.shape == (1, 4)
    assert torch.equal(dropped[0], torch.tensor([1.0, 0.25, 0.2, 1.0]))
    assert kept.shape == (2, 4)
    assert torch.equal(kept[0], torch.tensor([3.0, 0.5, 0.1, 1.0]))


def test_empty_or_missing_label_file_returns_empty_tensor(tmp_path: Path):
    missing = tmp_path / "missing.txt"
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")

    assert load_label_file(missing).shape == (0, 4)
    assert load_label_file(empty).shape == (0, 4)
