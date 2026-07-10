#!/usr/bin/env python3
"""Validate that a P2 feature cache matches its requested source contract."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


SPLITS = ("train", "val", "test")


def _background_split(path: Path) -> str:
    value = int(hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 70:
        return "train"
    if value < 85:
        return "val"
    return "test"


def _resolved(path: str | Path | None) -> str | None:
    return str(Path(path).resolve()) if path is not None else None


def _expected_backgrounds(
    background_source: Path | None,
    primary_counts: dict[str, int],
    fraction: float,
) -> dict[str, set[str]]:
    by_split: dict[str, list[Path]] = {split: [] for split in SPLITS}
    if background_source is None or not background_source.exists():
        return {split: set() for split in SPLITS}
    for path in sorted(background_source.rglob("*.npy")):
        by_split[_background_split(path)].append(path)
    return {
        split: {
            str(path)
            for path in paths[: int(math.ceil(primary_counts[split] * max(fraction, 0.0)))]
        }
        for split, paths in by_split.items()
    }


def validate_cache_provenance(
    cache_dir: Path,
    *,
    source: Path,
    background_source: Path | None,
    background_fraction: float,
    augmentation_config: Path | None,
    augmentation_seed: int,
    augmentation_variants_per_sample: int,
) -> dict[str, Any]:
    failures: list[str] = []
    yaml_path = cache_dir / "dataset.yaml"
    manifest_path = cache_dir / "manifest.csv"
    if not yaml_path.is_file():
        failures.append(f"missing {yaml_path}")
    if not manifest_path.is_file():
        failures.append(f"missing {manifest_path}")
    if failures:
        return {"status": "fail", "cache_dir": str(cache_dir), "failures": failures}

    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    provenance = meta.get("provenance") or {}
    expected_provenance = {
        "source_dataset": _resolved(source),
        "background_source": _resolved(background_source),
        "augmentation_config": _resolved(augmentation_config),
        "augmentation_seed": int(augmentation_seed),
        "augmentation_variants_per_sample": int(augmentation_variants_per_sample),
    }
    observed_provenance = {
        key: provenance.get(key) for key in expected_provenance
    }
    for key, expected in expected_provenance.items():
        observed = observed_provenance[key]
        if key.endswith("source") or key in {"source_dataset", "augmentation_config"}:
            observed = _resolved(observed) if observed is not None else None
        if observed != expected:
            failures.append(f"provenance {key}: expected {expected!r}, observed {observed!r}")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    primary_paths = {
        split: {str(path) for path in sorted((source / split / "signals").glob("*.npy"))}
        for split in SPLITS
    }
    primary_counts = {split: len(paths) for split, paths in primary_paths.items()}
    expected_backgrounds = _expected_backgrounds(
        background_source,
        primary_counts,
        background_fraction,
    )
    observed_primary: dict[str, set[str]] = {split: set() for split in SPLITS}
    observed_backgrounds: dict[str, set[str]] = {split: set() for split in SPLITS}
    row_counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        split = row.get("split", "")
        source_kind = row.get("source_kind", "")
        if split not in SPLITS:
            failures.append(f"manifest contains unknown split {split!r}")
            continue
        row_counts[(split, source_kind)] += 1
        if source_kind == "particle":
            observed_primary[split].add(row.get("source_path", ""))
        elif source_kind == "background":
            observed_backgrounds[split].add(row.get("source_path", ""))

    for split in SPLITS:
        if observed_primary[split] != primary_paths[split]:
            failures.append(f"{split}: primary source path set differs from requested source")
        if observed_backgrounds[split] != expected_backgrounds[split]:
            failures.append(f"{split}: background source path set differs from requested fraction")
        expected_particle_aug = primary_counts[split] * augmentation_variants_per_sample if split == "train" else 0
        expected_background_aug = len(expected_backgrounds[split]) * augmentation_variants_per_sample if split == "train" else 0
        if row_counts[(split, "particle_augmented")] != expected_particle_aug:
            failures.append(
                f"{split}: expected {expected_particle_aug} particle_augmented rows, "
                f"observed {row_counts[(split, 'particle_augmented')]}"
            )
        if row_counts[(split, "background_augmented")] != expected_background_aug:
            failures.append(
                f"{split}: expected {expected_background_aug} background_augmented rows, "
                f"observed {row_counts[(split, 'background_augmented')]}"
            )

    recorded_fraction = provenance.get("background_fraction")
    fraction_metadata_status = (
        "match"
        if recorded_fraction is not None and float(recorded_fraction) == float(background_fraction)
        else "missing_legacy"
        if recorded_fraction is None
        else "mismatch"
    )
    if fraction_metadata_status == "mismatch":
        failures.append(
            f"provenance background_fraction: expected {background_fraction}, "
            f"observed {recorded_fraction}"
        )

    return {
        "status": "pass" if not failures else "fail",
        "cache_dir": str(cache_dir),
        "expected_provenance": expected_provenance,
        "observed_provenance": observed_provenance,
        "requested_background_fraction": float(background_fraction),
        "recorded_background_fraction": recorded_fraction,
        "background_fraction_metadata_status": fraction_metadata_status,
        "primary_counts": primary_counts,
        "expected_background_counts": {
            split: len(paths) for split, paths in expected_backgrounds.items()
        },
        "row_counts": {
            f"{split}:{kind}": count
            for (split, kind), count in sorted(row_counts.items())
        },
        "failures": failures,
        "interpretation": (
            "Pass means manifest source paths and augmentation multiplicities match the requested "
            "cache contract. Legacy caches may lack the recorded background fraction only when "
            "their selected background path sets still match exactly."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--background-source", type=Path, default=None)
    parser.add_argument("--background-fraction", type=float, required=True)
    parser.add_argument("--augmentation-config", type=Path, default=None)
    parser.add_argument("--augmentation-seed", type=int, default=42)
    parser.add_argument("--augmentation-variants-per-sample", type=int, default=0)
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_cache_provenance(
        args.cache_dir,
        source=args.source,
        background_source=args.background_source,
        background_fraction=args.background_fraction,
        augmentation_config=args.augmentation_config,
        augmentation_seed=args.augmentation_seed,
        augmentation_variants_per_sample=args.augmentation_variants_per_sample,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
