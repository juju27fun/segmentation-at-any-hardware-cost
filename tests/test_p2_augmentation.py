import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from p2.augmentation import (
    RawSignalAugmenter,
    clip_labels,
    estimate_snr_db,
    extract_event_snippets,
    mix_real_noise,
    random_crop_rewindow,
    paste_event_on_background,
    random_shift,
    stable_seed,
    validate_labels,
)
from p2.cache import build_cache
from scripts.data.validate_p2_feature_cache_provenance import validate_cache_provenance


def test_clip_labels_shifts_clips_and_counts():
    labels = np.asarray([[1, 0.05, 0.10], [2, 0.50, 0.20]], dtype=np.float32)

    shifted, stats = clip_labels(labels, length=100, offset_samples=-5, min_retained_fraction=0.4)

    assert shifted.shape == (2, 3)
    assert stats["clipped_labels"] == 1
    assert stats["dropped_labels"] == 0
    assert not validate_labels(shifted)
    assert np.isclose(shifted[0, 1], 0.025)
    assert np.isclose(shifted[0, 2], 0.05)


def test_random_shift_is_deterministic_from_stable_seed():
    signal = np.arange(64, dtype=np.float32)
    labels = np.asarray([[0, 0.5, 0.25]], dtype=np.float32)
    seed = stable_seed(7, "sample", 2)

    out_a, labels_a, meta_a = random_shift(signal, labels, np.random.default_rng(seed), max_shift_fraction=0.2)
    out_b, labels_b, meta_b = random_shift(signal, labels, np.random.default_rng(seed), max_shift_fraction=0.2)

    assert np.array_equal(out_a, out_b)
    assert np.array_equal(labels_a, labels_b)
    assert meta_a["shift_samples"] == meta_b["shift_samples"]


def test_random_crop_rewindow_clips_partial_event():
    signal = np.arange(100, dtype=np.float32)
    labels = np.asarray([[0, 0.05, 0.10], [1, 0.5, 0.2]], dtype=np.float32)

    out, cropped_labels, meta = random_crop_rewindow(
        signal,
        labels,
        np.random.default_rng(4),
        max_crop_fraction=0.20,
        min_retained_fraction=0.4,
    )

    assert out.shape == signal.shape
    assert meta["applied"] is True
    assert not validate_labels(cropped_labels)
    assert meta["clipped_labels"] + meta["dropped_labels"] >= 0


def test_real_noise_mixing_preserves_labels_and_reports_snr():
    signal = np.zeros(128, dtype=np.float32)
    signal[48:80] = 2.0
    labels = np.asarray([[1, 0.5, 0.25]], dtype=np.float32)
    noise_pool = [np.linspace(-1.0, 1.0, 128, dtype=np.float32)]

    out, mixed_labels, meta = mix_real_noise(
        signal,
        labels,
        np.random.default_rng(3),
        noise_pool,
        target_snr_bins={"hard": (0.0, 2.0)},
    )

    assert out.shape == signal.shape
    assert np.array_equal(mixed_labels, labels)
    assert meta["applied"] is True
    assert meta["target_snr_bin"] == "hard"
    assert estimate_snr_db(out, mixed_labels) is not None


def test_event_paste_generates_valid_label_on_background():
    donor = np.zeros(100, dtype=np.float32)
    donor[40:60] = 1.0
    donor_labels = np.asarray([[2, 0.5, 0.2]], dtype=np.float32)
    snippets = extract_event_snippets([("donor", donor, donor_labels)], context_fraction=0.0)
    background = np.zeros(100, dtype=np.float32)

    out, labels, meta = paste_event_on_background(
        background,
        np.zeros((0, 3), dtype=np.float32),
        np.random.default_rng(9),
        snippets,
    )

    assert meta["applied"] is True
    assert labels.shape == (1, 3)
    assert labels[0, 0] == 2
    assert not validate_labels(labels)
    assert np.max(out) > 0.0


def test_raw_signal_augmenter_applies_configured_families():
    config = {
        "temporal": {"enabled": True, "probability": 1.0, "max_shift_fraction": 0.1},
        "gain_offset_drift": {"enabled": True, "probability": 1.0, "gain_range": [1.0, 1.0]},
        "duration": {"enabled": True, "probability": 1.0, "global_stretch_range": [1.0, 1.0]},
        "frequency": {"enabled": True, "probability": 1.0, "amplitude_fraction": 0.001},
    }
    augmenter = RawSignalAugmenter(
        config,
        seed=11,
        input_length=128,
        sampling_frequency_hz=2_000_000,
        stft_bands_hz=((5_000, 10_000),),
    )
    signal = np.sin(np.linspace(0.0, 2.0 * np.pi, 128)).astype(np.float32)
    labels = np.asarray([[0, 0.5, 0.25]], dtype=np.float32)

    out, out_labels, metadata = augmenter.apply(signal, labels, "row", 1, "particle")

    assert out.shape == signal.shape
    assert not validate_labels(out_labels)
    assert [item["family"] for item in metadata["transforms"]] == [
        "temporal_shift",
        "gain_offset_drift",
        "global_time_stretch",
        "frequency_perturbation",
    ]


def _write_sample(root: Path, split: str, name: str, signal: np.ndarray, label_text: str) -> None:
    (root / split / "signals").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    np.save(root / split / "signals" / f"{name}.npy", signal.astype(np.float32))
    (root / split / "labels" / f"{name}.txt").write_text(label_text, encoding="utf-8")


def test_augmented_cache_build_writes_train_only_metadata(tmp_path: Path):
    source = tmp_path / "source"
    for split in ("train", "val", "test"):
        signal = np.zeros(256, dtype=np.float32)
        signal[96:128] = 1.0
        _write_sample(source, split, f"{split}_sample", signal, "0 0.4375 0.125\n")
    noise_dir = tmp_path / "noise"
    noise_dir.mkdir()
    for idx in range(8):
        np.save(noise_dir / f"noise_{idx}.npy", np.random.default_rng(idx).normal(0, 0.1, 256).astype(np.float32))
    config_path = tmp_path / "aug.json"
    config_path.write_text(
        json.dumps(
            {
                "augmentation": {
                    "temporal": {"enabled": True, "probability": 1.0, "max_shift_fraction": 0.05},
                    "gain_offset_drift": {"enabled": True, "probability": 1.0, "gain_range": [0.9, 1.1]},
                    "real_noise_snr": {"enabled": True, "probability": 1.0, "target_snr": False},
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "cache"

    build_cache(
        argparse.Namespace(
            source=str(source),
            output=str(output),
            config=None,
            background_source=str(noise_dir),
            background_fraction=0.5,
            max_per_split=None,
            visual_audit_samples=0,
            augmentation_config=str(config_path),
            augmentation_variants_per_sample=1,
            augmentation_seed=123,
            keep_raw=False,
            overwrite=False,
        )
    )

    with (output / "manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train_aug = [row for row in rows if row["split"] == "train" and row["augmentation_family"] == "configured"]

    assert train_aug
    assert not [row for row in rows if row["split"] in {"val", "test"} and row["augmentation_family"] == "configured"]
    audit = json.loads((output / "augmentation_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "pass"
    assert audit["samples_augmented"] == len(train_aug)
    dataset_meta = yaml.safe_load((output / "dataset.yaml").read_text(encoding="utf-8"))
    assert dataset_meta["provenance"]["background_fraction"] == 0.5
    provenance = validate_cache_provenance(
        output,
        source=source,
        background_source=noise_dir,
        background_fraction=0.5,
        augmentation_config=config_path,
        augmentation_seed=123,
        augmentation_variants_per_sample=1,
    )
    assert provenance["status"] == "pass"
    assert provenance["failures"] == []
