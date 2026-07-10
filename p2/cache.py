"""Build the P2 multimodal feature cache.

Input layout is the P1 YOLO-1D dataset convention:

    dataset/{train,val,test}/signals/*.npy
    dataset/{train,val,test}/labels/*.txt

Output layout keeps YOLO labels but stores normalized multi-channel features:

    cache/{train,val,test}/features/*.npy  # shape (C, L), float32
    cache/{train,val,test}/labels/*.txt
    cache/manifest.csv
    cache/dataset.yaml
    cache/feature_stats.json

The implementation intentionally depends only on NumPy plus optional PyYAML and
Matplotlib. Hilbert and STFT features are implemented with NumPy FFTs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np

from p2.augmentation import (
    RawSignalAugmenter,
    extract_event_snippets,
    load_yolo_labels,
    validate_labels,
    write_yolo_labels,
)
from p2.features import FeatureConfig, RunningStats, compute_features

try:
    import yaml
except Exception:  # pragma: no cover - optional runtime dependency.
    yaml = None


SPLITS = ("train", "val", "test")
KNOWN_NAMES = ("2um", "4um", "10um")


def _load_yaml(path: Path) -> dict:
    if not path.is_file() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, data: dict) -> None:
    if yaml is None:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _first_channel_value(channels: list, name: str, key: str, default: float) -> float:
    for item in channels:
        if isinstance(item, dict) and item.get("name") == name and key in item:
            return float(item[key])
    return default


def _config_from_yaml(path: Path | None) -> FeatureConfig:
    if path is None:
        return FeatureConfig()
    meta = _load_yaml(path)
    data = meta.get("data") or {}
    features = meta.get("features") or {}
    stft = features.get("stft") or {}
    channels = features.get("channels") or []
    bands: list[tuple[float, float]] = []
    for item in channels:
        if isinstance(item, dict) and item.get("source") == "stft_band_energy":
            bands.append((float(item["low_hz"]), float(item["high_hz"])))
    defaults = FeatureConfig()
    return FeatureConfig(
        sampling_frequency_hz=float(data.get("sampling_frequency_hz", defaults.sampling_frequency_hz)),
        input_length=int(data.get("input_length", defaults.input_length)),
        stft_n_fft=int(stft.get("n_fft", defaults.stft_n_fft)),
        stft_hop_length=int(stft.get("hop_length", defaults.stft_hop_length)),
        stft_bands_hz=tuple(bands) if bands else defaults.stft_bands_hz,
        clip_sigma=float(_first_channel_value(channels, "signal_clip_z", "clip_sigma", defaults.clip_sigma)),
        epsilon=float(_first_channel_value(channels, "log_hilbert_envelope_z", "epsilon", defaults.epsilon)),
    )


def _stable_id(path: Path) -> str:
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]


def _load_signal(path: Path, length: int) -> np.ndarray:
    signal = np.load(path).astype(np.float32)
    if signal.ndim > 1:
        signal = signal.reshape(-1)
    if signal.size == length:
        return signal
    if signal.size > length:
        start = (signal.size - length) // 2
        return signal[start : start + length].astype(np.float32, copy=False)
    out = np.zeros(length, dtype=np.float32)
    start = (length - signal.size) // 2
    out[start : start + signal.size] = signal
    return out


def _label_count(path: Path) -> tuple[int, bool]:
    if not path.is_file() or path.stat().st_size == 0:
        return 0, False
    count = 0
    has_ambiguous = False
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            count += 1
            if int(float(line.split()[0])) == 3:
                has_ambiguous = True
    return count, has_ambiguous


def _label_count_from_array(labels: np.ndarray) -> tuple[int, bool]:
    if labels.size == 0:
        return 0, False
    return int(labels.shape[0]), bool(np.any(labels[:, 0].astype(int) == 3))


def _iter_source_items(
    source: Path,
    split: str,
    max_items: int | None = None,
) -> Iterable[tuple[Path, Path]]:
    signals_dir = source / split / "signals"
    labels_dir = source / split / "labels"
    for idx, signal_path in enumerate(sorted(signals_dir.glob("*.npy"))):
        if max_items is not None and idx >= max_items:
            break
        yield signal_path, labels_dir / f"{signal_path.stem}.txt"


def _background_split(path: Path) -> str:
    value = int(hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 70:
        return "train"
    if value < 85:
        return "val"
    return "test"


def _collect_backgrounds(background_source: Path | None, primary_counts: dict[str, int], fraction: float) -> dict[str, list[Path]]:
    by_split = {split: [] for split in SPLITS}
    if background_source is None or not background_source.exists():
        return by_split
    for path in sorted(background_source.rglob("*.npy")):
        by_split[_background_split(path)].append(path)
    for split in SPLITS:
        limit = int(math.ceil(primary_counts.get(split, 0) * max(fraction, 0.0)))
        by_split[split] = by_split[split][:limit]
    return by_split


def _copy_or_empty_label(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copy2(src, dst)
    else:
        dst.write_text("", encoding="utf-8")


def _load_noise_pool(paths: list[Path], length: int, max_items: int = 256) -> list[np.ndarray]:
    pool: list[np.ndarray] = []
    for path in paths[:max_items]:
        try:
            pool.append(_load_signal(path, length))
        except Exception:
            continue
    return pool


def _write_raw_feature_row(
    *,
    output: Path,
    raw_root: Path,
    split: str,
    row_id: str,
    source_kind: str,
    source_path: Path,
    signal: np.ndarray,
    labels: np.ndarray,
    cfg: FeatureConfig,
    stats: RunningStats,
    manifest_rows: list[dict],
    channel_names_ref: list[str] | None,
    augmentation_family: str = "none",
    augmentation_index: int = 0,
    augmentation_metadata: dict | None = None,
) -> list[str]:
    out_name = f"{row_id}.npy"
    raw_path = raw_root / split / out_name
    feature_rel = Path(split) / "features" / out_name
    label_out = output / split / "labels" / f"{row_id}.txt"
    features, names = compute_features(signal, cfg)
    if channel_names_ref and channel_names_ref != names:
        raise RuntimeError("feature channel names changed during build")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    label_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(raw_path, features)
    write_yolo_labels(label_out, labels)
    if split == "train":
        stats.update(features)
    n_labels, has_ambiguous = _label_count_from_array(labels)
    manifest_rows.append(
        {
            "split": split,
            "id": row_id,
            "source_kind": source_kind,
            "source_path": str(source_path),
            "raw_feature_path": str(raw_path.relative_to(output)),
            "feature_path": str(feature_rel),
            "label_path": str(label_out.relative_to(output)),
            "n_labels": n_labels,
            "has_ambiguous": int(has_ambiguous),
            "augmentation_family": augmentation_family,
            "augmentation_index": int(augmentation_index),
            "augmentation_metadata": json.dumps(augmentation_metadata or {}, sort_keys=True),
        }
    )
    return names


def _build_raw_cache(args: argparse.Namespace, cfg: FeatureConfig) -> tuple[list[dict], list[str], dict]:
    source = Path(args.source)
    output = Path(args.output)
    raw_root = output / "_raw_features"
    manifest_rows: list[dict] = []
    channel_names: list[str] | None = None
    stats = RunningStats()
    max_per_split = int(args.max_per_split) if args.max_per_split else None
    primary_counts = {
        split: sum(1 for _ in _iter_source_items(source, split, max_per_split))
        for split in SPLITS
    }
    backgrounds = _collect_backgrounds(
        Path(args.background_source) if args.background_source else None,
        primary_counts,
        float(args.background_fraction),
    )
    augmentation_config = Path(args.augmentation_config) if getattr(args, "augmentation_config", None) else None
    augmentation_variants = int(getattr(args, "augmentation_variants_per_sample", 0) or 0)
    augmentation_seed = int(getattr(args, "augmentation_seed", 42))
    train_noise_pool = _load_noise_pool(backgrounds["train"], cfg.input_length)
    train_particle_items: list[tuple[str, np.ndarray, np.ndarray]] = []
    if augmentation_config is not None:
        for signal_path, label_path in _iter_source_items(source, "train", max_per_split):
            labels = load_yolo_labels(label_path)
            if labels.size:
                train_particle_items.append(
                    (
                        signal_path.stem,
                        _load_signal(signal_path, cfg.input_length),
                        labels,
                    )
                )
    snippets = extract_event_snippets(train_particle_items) if train_particle_items else []
    augmenter = RawSignalAugmenter.from_path(
        augmentation_config,
        seed=augmentation_seed,
        input_length=cfg.input_length,
        sampling_frequency_hz=cfg.sampling_frequency_hz,
        stft_bands_hz=cfg.stft_bands_hz,
        noise_pool=train_noise_pool,
        snippets=snippets,
    )

    for split in SPLITS:
        (raw_root / split).mkdir(parents=True, exist_ok=True)
        (output / split / "features").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)

        for signal_path, label_path in _iter_source_items(source, split, max_per_split):
            signal = _load_signal(signal_path, cfg.input_length)
            labels = load_yolo_labels(label_path)
            names = _write_raw_feature_row(
                output=output,
                raw_root=raw_root,
                split=split,
                row_id=signal_path.stem,
                source_kind="particle",
                source_path=signal_path,
                signal=signal,
                labels=labels,
                cfg=cfg,
                stats=stats,
                manifest_rows=manifest_rows,
                channel_names_ref=channel_names,
            )
            if channel_names is None:
                channel_names = names
            if split == "train" and augmenter is not None and augmentation_variants > 0:
                for aug_idx in range(1, augmentation_variants + 1):
                    aug_signal, aug_labels, metadata = augmenter.apply(
                        signal,
                        labels,
                        source_id=signal_path.stem,
                        augmentation_index=aug_idx,
                        source_kind="particle",
                    )
                    errors = validate_labels(aug_labels)
                    if errors:
                        raise ValueError(f"invalid augmented labels for {signal_path}: {errors[:3]}")
                    _write_raw_feature_row(
                        output=output,
                        raw_root=raw_root,
                        split=split,
                        row_id=f"{signal_path.stem}_aug{aug_idx:03d}",
                        source_kind="particle_augmented",
                        source_path=signal_path,
                        signal=aug_signal,
                        labels=aug_labels,
                        cfg=cfg,
                        stats=stats,
                        manifest_rows=manifest_rows,
                        channel_names_ref=channel_names,
                        augmentation_family="configured",
                        augmentation_index=aug_idx,
                        augmentation_metadata=metadata,
                    )

        for bg_path in backgrounds[split]:
            bg_id = f"background_{_stable_id(bg_path)}"
            signal = _load_signal(bg_path, cfg.input_length)
            names = _write_raw_feature_row(
                output=output,
                raw_root=raw_root,
                split=split,
                row_id=bg_id,
                source_kind="background",
                source_path=bg_path,
                signal=signal,
                labels=np.zeros((0, 3), dtype=np.float32),
                cfg=cfg,
                stats=stats,
                manifest_rows=manifest_rows,
                channel_names_ref=channel_names,
            )
            if channel_names is None:
                channel_names = names
            if split == "train" and augmenter is not None and augmentation_variants > 0:
                for aug_idx in range(1, augmentation_variants + 1):
                    aug_signal, aug_labels, metadata = augmenter.apply(
                        signal,
                        np.zeros((0, 3), dtype=np.float32),
                        source_id=bg_id,
                        augmentation_index=aug_idx,
                        source_kind="background",
                    )
                    errors = validate_labels(aug_labels)
                    if errors:
                        raise ValueError(f"invalid augmented background labels for {bg_path}: {errors[:3]}")
                    _write_raw_feature_row(
                        output=output,
                        raw_root=raw_root,
                        split=split,
                        row_id=f"{bg_id}_aug{aug_idx:03d}",
                        source_kind="background_augmented",
                        source_path=bg_path,
                        signal=aug_signal,
                        labels=aug_labels,
                        cfg=cfg,
                        stats=stats,
                        manifest_rows=manifest_rows,
                        channel_names_ref=channel_names,
                        augmentation_family="configured",
                        augmentation_index=aug_idx,
                        augmentation_metadata=metadata,
                    )

    if channel_names is None:
        raise RuntimeError(f"no input signals found under {source}")
    audit = augmenter.audit.as_dict() if augmenter is not None else None
    return manifest_rows, channel_names, {**stats.as_dict(), "_augmentation_audit": audit}


def _normalize_cache(output: Path, rows: list[dict], stats: dict) -> None:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    for row in rows:
        raw_path = output / row["raw_feature_path"]
        out_path = output / row["feature_path"]
        features = np.load(raw_path).astype(np.float32)
        features = (features - mean[:, None]) / np.maximum(std[:, None], 1e-6)
        np.save(out_path, features.astype(np.float32))


def _write_manifest(output: Path, rows: list[dict]) -> None:
    fieldnames = [
        "split",
        "id",
        "source_kind",
        "source_path",
        "feature_path",
        "label_path",
        "n_labels",
        "has_ambiguous",
        "augmentation_family",
        "augmentation_index",
        "augmentation_metadata",
    ]
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _write_dataset_yaml(output: Path, args: argparse.Namespace, cfg: FeatureConfig, channel_names: list[str], stats: dict, rows: list[dict]) -> None:
    split_counts = {}
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        split_counts[split] = {
            "total": len(split_rows),
            "particle": sum(1 for row in split_rows if row["source_kind"] == "particle"),
            "background": sum(1 for row in split_rows if row["source_kind"] == "background"),
            "augmented": sum(1 for row in split_rows if row.get("augmentation_family") != "none"),
            "ambiguous_files": sum(int(row["has_ambiguous"]) for row in split_rows),
        }
    augmentation_audit = stats.get("_augmentation_audit")
    meta = {
        "path": str(output.resolve()),
        "train": "train/features",
        "val": "val/features",
        "test": "test/features",
        "feature_layout": "CxL",
        "feature_dtype": "float32",
        "nc_known": 3,
        "known_names": list(KNOWN_NAMES),
        "ambiguous_class": {
            "name": "unclear",
            "source_id": 3,
            "policy": "localize_but_mask_class_loss",
        },
        "sampling_frequency_hz": cfg.sampling_frequency_hz,
        "signal_lengths": {"particles": cfg.input_length},
        "features": {
            "channels": channel_names,
            "normalization": "train_split_channel_zscore",
            "normalization_stats_json": "feature_stats.json",
            "stft": {
                "n_fft": cfg.stft_n_fft,
                "hop_length": cfg.stft_hop_length,
                "bands_hz": [list(band) for band in cfg.stft_bands_hz],
            },
            "clip_sigma": cfg.clip_sigma,
            "epsilon": cfg.epsilon,
        },
        "splits": split_counts,
        "provenance": {
            "source_dataset": str(Path(args.source).resolve()),
            "background_source": str(Path(args.background_source).resolve()) if args.background_source else None,
            "background_fraction": float(args.background_fraction),
            "builder": "segmentation-at-any-hardware-cost/scripts/data/build_feature_cache.py",
            "augmentation_config": str(Path(args.augmentation_config).resolve()) if getattr(args, "augmentation_config", None) else None,
            "augmentation_seed": int(getattr(args, "augmentation_seed", 42)),
            "augmentation_variants_per_sample": int(getattr(args, "augmentation_variants_per_sample", 0) or 0),
        },
        "augmentation": {
            "enabled": augmentation_audit is not None,
            "train_only": True,
            "audit_json": "augmentation_audit.json" if augmentation_audit is not None else None,
            "normalization_order": "augment_raw_train_signal_then_compute_features_then_train_split_channel_zscore",
        },
        "audit_results": {
            "feature_cache_build": {
                "status": "generated_not_verified",
                "note": "Run segmentation-at-any-hardware-cost/scripts/data/verify_feature_cache.py to populate verification status.",
            }
        },
    }
    _write_yaml(output / "dataset.yaml", meta)
    feature_stats = {key: value for key, value in stats.items() if not key.startswith("_")}
    with (output / "feature_stats.json").open("w", encoding="utf-8") as f:
        json.dump({"channels": channel_names, **feature_stats}, f, indent=2)
    if augmentation_audit is not None:
        with (output / "augmentation_audit.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "status": "pass" if augmentation_audit.get("invalid_labels", 0) == 0 and augmentation_audit.get("nonfinite_signals", 0) == 0 else "fail",
                    "config": str(Path(args.augmentation_config).resolve()) if getattr(args, "augmentation_config", None) else None,
                    "seed": int(getattr(args, "augmentation_seed", 42)),
                    "variants_per_sample": int(getattr(args, "augmentation_variants_per_sample", 0) or 0),
                    **augmentation_audit,
                },
                f,
                indent=2,
            )


def _write_visual_audit(output: Path, rows: list[dict], max_samples: int) -> None:
    if max_samples <= 0:
        return
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    sample_rows = rows[:max_samples]
    if not sample_rows:
        return
    fig, axes = plt.subplots(len(sample_rows), 1, figsize=(12, 2.6 * len(sample_rows)), squeeze=False)
    for ax, row in zip(axes[:, 0], sample_rows):
        features = np.load(output / row["feature_path"])
        ax.plot(features[0], lw=0.8, label="signal")
        if features.shape[0] > 2:
            ax.plot(features[2], lw=0.8, alpha=0.75, label="envelope")
        ax.set_xlim(0, features.shape[-1])
        ax.set_ylabel(row["split"])
        ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    audit_dir = output / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(audit_dir / "feature_cache_visual_audit.pdf")
    plt.close(fig)


def build_cache(args: argparse.Namespace) -> None:
    output = Path(args.output)
    if output.exists() and args.overwrite:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = _config_from_yaml(Path(args.config) if args.config else None)
    rows, channel_names, stats = _build_raw_cache(args, cfg)
    _normalize_cache(output, rows, stats)
    _write_manifest(output, rows)
    _write_dataset_yaml(output, args, cfg, channel_names, stats, rows)
    _write_visual_audit(output, rows, int(args.visual_audit_samples))
    if not args.keep_raw:
        shutil.rmtree(output / "_raw_features")
    print(
        json.dumps(
            {
                "status": "built",
                "output": str(output),
                "rows": len(rows),
                "channels": channel_names,
            },
            indent=2,
        )
    )
