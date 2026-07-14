"""Content-identity audits for P2 background evaluation populations."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_rows(cache_root: Path) -> list[dict[str, str]]:
    with (cache_root / "manifest.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _source_path(row: dict[str, str], source_root: Path, noise_root: Path) -> Path:
    if row["source_kind"] == "particle":
        return source_root / row["split"] / "signals" / f"{row['id']}.npy"
    return noise_root / Path(row["source_path"]).name


def resolve_registered_source_roots(cache_root: Path, workspace_root: Path) -> tuple[Path, Path]:
    """Resolve migrated source roots from the workspace dataset registry."""
    metadata = yaml.safe_load((cache_root / "dataset.yaml").read_text(encoding="utf-8")) or {}
    provenance = metadata.get("provenance") or {}
    source_name = Path(str(provenance.get("source_dataset") or "")).name
    registry_path = workspace_root / "datasets/registry/index.yaml"
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or []
    source_entry = next(
        (
            entry
            for entry in registry
            if source_name and source_name in str((entry.get("producer") or {}).get("command") or "")
        ),
        None,
    )
    noise_entry = next((entry for entry in registry if entry.get("id") == "noise"), None)
    if source_entry is None or noise_entry is None:
        raise ValueError(
            f"could not resolve registered source roots for cache {cache_root}; "
            f"source={source_name!r}"
        )
    source_root = workspace_root / "datasets" / str(source_entry["path"])
    noise_root = workspace_root / "datasets" / str(noise_entry["path"])
    if not source_root.is_dir() or not noise_root.is_dir():
        raise FileNotFoundError(
            f"registered source roots are unavailable: source={source_root}, noise={noise_root}"
        )
    return source_root, noise_root


def source_identity_rows(
    cache_root: Path,
    source_root: Path,
    noise_root: Path,
) -> list[dict[str, Any]]:
    """Return identities for unaugmented cache rows using raw source bytes."""
    rows = []
    missing = []
    for row in _manifest_rows(cache_root):
        if row["source_kind"] not in {"particle", "background"}:
            continue
        path = _source_path(row, source_root, noise_root)
        if not path.is_file():
            missing.append(str(path))
            continue
        rows.append(
            {
                "split": row["split"],
                "sample_id": row["id"],
                "source_kind": row["source_kind"],
                "source_name": path.name,
                "source_path": str(path),
                "content_sha256": sha256_file(path),
                "n_labels": int(row["n_labels"]),
                "is_background_evaluation_row": int(row["n_labels"]) == 0,
            }
        )
    if missing:
        preview = ", ".join(missing[:3])
        raise FileNotFoundError(f"could not resolve {len(missing)} cache source rows; examples: {preview}")
    return rows


def audit_background_identity(
    cache_root: Path,
    source_root: Path,
    noise_root: Path,
    external_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    """Audit split identity and an optional external population by content hash."""
    identities = source_identity_rows(cache_root, source_root, noise_root)
    by_split = {
        split: [row for row in identities if row["split"] == split]
        for split in ("train", "val", "test")
    }
    background_by_split = {
        split: [row for row in rows if row["is_background_evaluation_row"]]
        for split, rows in by_split.items()
    }
    hashes_by_split = {
        split: {str(row["content_sha256"]) for row in rows}
        for split, rows in by_split.items()
    }

    cross_split = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = hashes_by_split[left] & hashes_by_split[right]
        right_rows = [row for row in by_split[right] if row["content_sha256"] in overlap]
        cross_split.append(
            {
                "left_split": left,
                "right_split": right,
                "overlapping_unique_contents": len(overlap),
                "right_rows": len(right_rows),
                "right_event_rows": sum(not row["is_background_evaluation_row"] for row in right_rows),
                "right_background_rows": sum(row["is_background_evaluation_row"] for row in right_rows),
            }
        )

    seen_before_test = hashes_by_split["train"] | hashes_by_split["val"]
    test_backgrounds = background_by_split["test"]
    strict_rows_by_hash: dict[str, dict[str, Any]] = {}
    for row in test_backgrounds:
        if row["content_sha256"] not in seen_before_test:
            strict_rows_by_hash.setdefault(str(row["content_sha256"]), row)

    external_rows = []
    for path in external_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"external background not found: {path}")
        external_rows.append(
            {
                "source_name": path.name,
                "source_path": str(path),
                "content_sha256": sha256_file(path),
            }
        )
    cache_names = {str(row["source_name"]) for row in identities}
    cache_hashes = {str(row["content_sha256"]) for row in identities}
    external_name_overlap = [row for row in external_rows if row["source_name"] in cache_names]
    external_hash_overlap = [row for row in external_rows if row["content_sha256"] in cache_hashes]
    external_hash_counts = Counter(str(row["content_sha256"]) for row in external_rows)

    identity_rows = []
    for row in identities:
        item = dict(row)
        item["seen_in_train_or_validation"] = (
            row["split"] == "test" and row["content_sha256"] in seen_before_test
        )
        item["strict_test_background"] = (
            row["split"] == "test"
            and row["is_background_evaluation_row"]
            and strict_rows_by_hash.get(str(row["content_sha256"]), {}).get("sample_id") == row["sample_id"]
        )
        identity_rows.append(item)

    return {
        "schema_version": 1,
        "status": "pass" if not external_rows or not external_hash_overlap else "fail",
        "cache_root": str(cache_root),
        "source_root": str(source_root),
        "noise_root": str(noise_root),
        "cache_rows_by_split": {split: len(rows) for split, rows in by_split.items()},
        "background_evaluation_rows_by_split": {
            split: len(rows) for split, rows in background_by_split.items()
        },
        "background_unique_contents_by_split": {
            split: len({row["content_sha256"] for row in rows})
            for split, rows in background_by_split.items()
        },
        "cross_split_content_overlap": cross_split,
        "canonical_test_background": {
            "sample_rows": len(test_backgrounds),
            "unique_contents": len({row["content_sha256"] for row in test_backgrounds}),
            "rows_seen_in_train_or_validation": sum(
                row["content_sha256"] in seen_before_test for row in test_backgrounds
            ),
            "strict_content_disjoint_unique_rows": len(strict_rows_by_hash),
        },
        "external": {
            "rows": len(external_rows),
            "unique_contents": len(external_hash_counts),
            "duplicate_rows": sum(count - 1 for count in external_hash_counts.values()),
            "basename_overlap_rows": len(external_name_overlap),
            "content_overlap_rows": len(external_hash_overlap),
            "disjoint": not external_hash_overlap,
        },
        "identity_rows": identity_rows,
    }


def assert_external_backgrounds_disjoint(
    cache_root: Path,
    source_root: Path,
    noise_root: Path,
    external_paths: Iterable[Path],
) -> dict[str, Any]:
    report = audit_background_identity(cache_root, source_root, noise_root, external_paths)
    external = report["external"]
    if not external["disjoint"]:
        raise ValueError(
            "external background population is not content-disjoint from the cache: "
            f"{external['content_overlap_rows']}/{external['rows']} rows overlap"
        )
    return report
