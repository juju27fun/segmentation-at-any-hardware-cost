from __future__ import annotations

import csv
from pathlib import Path

import pytest

from p2.background_identity import assert_external_backgrounds_disjoint, audit_background_identity


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_external_background_identity_is_fail_closed(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    source = tmp_path / "source"
    noise = tmp_path / "noise"
    cache.mkdir()
    noise.mkdir()
    for split in ("train", "val", "test"):
        (source / split / "signals").mkdir(parents=True)
    (source / "train/signals/train.npy").write_bytes(b"train")
    (source / "val/signals/val.npy").write_bytes(b"val")
    (source / "test/signals/test.npy").write_bytes(b"test")
    (noise / "noise.npy").write_bytes(b"noise")
    _write_manifest(
        cache / "manifest.csv",
        [
            {"split": "train", "id": "train", "source_kind": "particle", "source_path": "old/train.npy", "n_labels": 0},
            {"split": "val", "id": "val", "source_kind": "particle", "source_path": "old/val.npy", "n_labels": 0},
            {"split": "test", "id": "test", "source_kind": "particle", "source_path": "old/test.npy", "n_labels": 0},
            {"split": "test", "id": "background_noise", "source_kind": "background", "source_path": "old/noise.npy", "n_labels": 0},
        ],
    )
    report = audit_background_identity(cache, source, noise, [noise / "noise.npy"])
    assert report["external"]["content_overlap_rows"] == 1
    assert report["external"]["disjoint"] is False
    with pytest.raises(ValueError, match="not content-disjoint"):
        assert_external_backgrounds_disjoint(cache, source, noise, [noise / "noise.npy"])


def test_strict_test_population_excludes_seen_content_and_duplicates(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    source = tmp_path / "source"
    noise = tmp_path / "noise"
    cache.mkdir()
    noise.mkdir()
    for split in ("train", "val", "test"):
        (source / split / "signals").mkdir(parents=True)
    for split, name, content in (
        ("train", "train", b"same"),
        ("val", "val", b"val"),
        ("test", "seen", b"same"),
        ("test", "fresh", b"fresh"),
        ("test", "fresh_copy", b"fresh"),
    ):
        (source / split / "signals" / f"{name}.npy").write_bytes(content)
    _write_manifest(
        cache / "manifest.csv",
        [
            {"split": split, "id": name, "source_kind": "particle", "source_path": f"old/{name}.npy", "n_labels": 0}
            for split, name in (("train", "train"), ("val", "val"), ("test", "seen"), ("test", "fresh"), ("test", "fresh_copy"))
        ],
    )
    report = audit_background_identity(cache, source, noise)
    assert report["canonical_test_background"]["sample_rows"] == 3
    assert report["canonical_test_background"]["rows_seen_in_train_or_validation"] == 1
    assert report["canonical_test_background"]["strict_content_disjoint_unique_rows"] == 1
