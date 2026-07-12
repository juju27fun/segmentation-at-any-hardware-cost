from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml


def load_module():
    path = Path("segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py")
    spec = importlib.util.spec_from_file_location("verify_feature_cache", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_source(root: Path, label: str) -> None:
    for split in ("train", "val", "test"):
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "labels" / "sample.txt").write_text(label, encoding="utf-8")


def make_cache(root: Path, source: Path, label: str) -> None:
    (root / "train" / "features").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    np.save(root / "train" / "features" / "sample.npy", np.zeros((1, 8), dtype=np.float32))
    (root / "train" / "labels" / "sample.txt").write_text(label, encoding="utf-8")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "signal_lengths": {"particles": 8},
                "provenance": {"source_dataset": str(source.resolve())},
            }
        ),
        encoding="utf-8",
    )
    (root / "feature_stats.json").write_text('{"channels": ["signal"]}', encoding="utf-8")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("split", "id", "source_kind", "feature_path", "label_path"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "split": "train",
                "id": "sample",
                "source_kind": "particle",
                "feature_path": "train/features/sample.npy",
                "label_path": "train/labels/sample.txt",
            }
        )


def test_expected_source_provenance_and_semantic_labels_pass(tmp_path: Path) -> None:
    module = load_module()
    source = tmp_path / "source"
    cache = tmp_path / "cache"
    make_source(source, "1 0.500000000 0.100000000\n")
    make_cache(cache, source, "1 0.5 0.1\n")

    report = module.verify(cache, expected_source=source)

    assert report["status"] == "pass"
    assert report["source_label_rows_checked"] == 1
    assert report["source_label_rows_matched"] == 1


def test_stale_cache_source_fails_even_when_tensor_shape_is_valid(tmp_path: Path) -> None:
    module = load_module()
    stored_source = tmp_path / "stored"
    expected_source = tmp_path / "expected"
    cache = tmp_path / "cache"
    make_source(stored_source, "1 0.5 0.1\n")
    make_source(expected_source, "2 0.5 0.1\n")
    make_cache(cache, stored_source, "1 0.5 0.1\n")

    report = module.verify(cache, expected_source=expected_source)

    assert report["status"] == "fail"
    assert report["source_label_rows_matched"] == 0
    assert any("provenance mismatch" in error for error in report["errors"])
    assert any("label mismatch" in error for error in report["errors"])


def test_relocated_source_passes_only_when_all_labels_match(tmp_path: Path) -> None:
    stored_source = tmp_path / "stored"
    relocated_source = tmp_path / "relocated"
    cache = tmp_path / "cache"
    make_source(stored_source, "1 0.5 0.1\n")
    make_source(relocated_source, "1 0.5000000 0.1000000\n")
    make_cache(cache, stored_source, "1 0.5 0.1\n")

    report = load_module().verify(
        cache,
        expected_source=relocated_source,
        allow_source_relocation=True,
    )

    assert report["status"] == "pass"
    assert report["source_label_rows_matched"] == report["source_label_rows_checked"] == 1
    assert any("provenance relocation" in warning for warning in report["warnings"])
