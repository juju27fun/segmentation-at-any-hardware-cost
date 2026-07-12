from __future__ import annotations

import csv
from pathlib import Path

import pytest

from detseg.metrics import compute_confusion_at_threshold, compute_map1d
from p2.thresholding import _load_background_paths


def test_perfect_three_class_predictions_preserve_evaluator_order() -> None:
    ground_truths = [[(0, 10.0, 20.0)], [(1, 30.0, 40.0)], [(2, 50.0, 60.0)]]
    predictions = [[(0, 0.99, 10.0, 20.0)], [(1, 0.99, 30.0, 40.0)], [(2, 0.99, 50.0, 60.0)]]

    metrics = compute_map1d(predictions, ground_truths, num_classes=3, iou_thresholds=(0.5,))
    confusion = compute_confusion_at_threshold(predictions, ground_truths, 3, 0.5)

    assert metrics["mAP@0.5"] == 1.0
    assert metrics["per_class_AP@0.5"] == [1.0, 1.0, 1.0]
    assert confusion[:3, :3].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_permuted_three_class_predictions_fail_identity_fixture() -> None:
    ground_truths = [[(0, 10.0, 20.0)], [(1, 30.0, 40.0)], [(2, 50.0, 60.0)]]
    predictions = [[(1, 0.99, 10.0, 20.0)], [(2, 0.99, 30.0, 40.0)], [(0, 0.99, 50.0, 60.0)]]

    metrics = compute_map1d(predictions, ground_truths, num_classes=3, iou_thresholds=(0.5,))
    confusion = compute_confusion_at_threshold(predictions, ground_truths, 3, 0.5)

    assert metrics["mAP@0.5"] == 0.0
    assert confusion[:3, :3].tolist() == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]


def _manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source_path", "source_kind", "split"))
        writer.writeheader()
        writer.writerows(rows)


def test_external_background_manifest_resolves_registered_noise_layout(tmp_path: Path) -> None:
    signal = tmp_path / "datasets/processed/noise/v1/noise.npy"
    signal.parent.mkdir(parents=True)
    signal.write_bytes(b"signal")
    manifest = tmp_path / "backgrounds.csv"
    _manifest(manifest, [{"source_path": "P0/data/processed/Noise/noise.npy", "source_kind": "background", "split": "test"}])

    assert _load_background_paths(manifest, "test", tmp_path) == [signal]
    assert _load_background_paths(manifest, "val", tmp_path) == []


def test_external_background_manifest_fails_closed_on_missing_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "backgrounds.csv"
    _manifest(manifest, [{"source_path": "P0/data/processed/Noise/missing.npy", "source_kind": "background", "split": "test"}])

    with pytest.raises(FileNotFoundError, match="1/1 unresolved"):
        _load_background_paths(manifest, "test", tmp_path)


def test_external_background_manifest_fails_closed_when_file_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="manifest not found"):
        _load_background_paths(tmp_path / "missing.csv", "test", tmp_path)
