"""Label-safe raw-signal augmentations for P2 cache building."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover - optional runtime dependency.
    yaml = None


LabelArray = np.ndarray


def stable_seed(global_seed: int, source_id: str, augmentation_index: int, family: str = "") -> int:
    payload = f"{global_seed}|{source_id}|{augmentation_index}|{family}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % (2**32)


def load_yolo_labels(path: Path) -> LabelArray:
    if not path.is_file() or path.stat().st_size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"bad label line in {path}: {line!r}")
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 3), dtype=np.float32)


def write_yolo_labels(path: Path, labels: LabelArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if labels.size == 0:
        path.write_text("", encoding="utf-8")
        return
    lines = []
    for cid, center, width in labels:
        lines.append(f"{int(round(float(cid)))} {float(center):.8f} {float(width):.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_labels(labels: LabelArray) -> list[str]:
    errors: list[str] = []
    for idx, row in enumerate(labels):
        cid, center, width = (float(row[0]), float(row[1]), float(row[2]))
        if cid < 0:
            errors.append(f"row {idx}: negative class id")
        if not (0.0 <= center <= 1.0):
            errors.append(f"row {idx}: center out of range: {center}")
        if not (0.0 < width <= 1.0):
            errors.append(f"row {idx}: width out of range: {width}")
        if center - width / 2.0 < -1e-6 or center + width / 2.0 > 1.0 + 1e-6:
            errors.append(f"row {idx}: interval outside signal")
    return errors


def clip_labels(
    labels: LabelArray,
    length: int,
    offset_samples: float = 0.0,
    scale: float = 1.0,
    min_retained_fraction: float = 0.4,
    min_width_samples: float = 1.0,
) -> tuple[LabelArray, dict[str, Any]]:
    """Map normalized intervals by ``x' = x * scale + offset`` and clip."""

    if labels.size == 0:
        return labels.copy(), {
            "input_labels": 0,
            "output_labels": 0,
            "clipped_labels": 0,
            "dropped_labels": 0,
            "min_retained_fraction": float(min_retained_fraction),
        }

    out: list[list[float]] = []
    clipped = 0
    dropped = 0
    retained: list[float] = []
    for cid, center, width in labels:
        left = (float(center) - float(width) / 2.0) * length
        right = (float(center) + float(width) / 2.0) * length
        mapped_left = left * scale + offset_samples
        mapped_right = right * scale + offset_samples
        new_left = max(0.0, mapped_left)
        new_right = min(float(length), mapped_right)
        original_width = max(mapped_right - mapped_left, 1e-12)
        retained_fraction = max(new_right - new_left, 0.0) / original_width
        if new_right <= new_left or (new_right - new_left) < min_width_samples or retained_fraction < min_retained_fraction:
            dropped += 1
            continue
        if abs(new_left - mapped_left) > 1e-6 or abs(new_right - mapped_right) > 1e-6:
            clipped += 1
        retained.append(retained_fraction)
        new_center = ((new_left + new_right) / 2.0) / length
        new_width = (new_right - new_left) / length
        out.append([float(cid), new_center, new_width])
    result = np.asarray(out, dtype=np.float32) if out else np.zeros((0, 3), dtype=np.float32)
    return result, {
        "input_labels": int(labels.shape[0]),
        "output_labels": int(result.shape[0]),
        "clipped_labels": int(clipped),
        "dropped_labels": int(dropped),
        "min_retained_fraction": float(min_retained_fraction),
        "mean_retained_fraction": float(np.mean(retained)) if retained else None,
    }


def _load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json" or yaml is None:
        return json.loads(text)
    return yaml.safe_load(text) or {}


def _section(config: dict[str, Any], *names: str) -> dict[str, Any]:
    for name in names:
        value = config.get(name)
        if isinstance(value, dict):
            return value
    return {}


def _enabled(section: dict[str, Any]) -> bool:
    return bool(section.get("enabled", False)) and float(section.get("probability", 1.0)) > 0.0


def _rng_choice(rng: np.random.Generator, items: list[Any]) -> Any:
    return items[int(rng.integers(0, len(items)))]


def _fit_length(signal: np.ndarray, length: int) -> np.ndarray:
    if signal.size == length:
        return signal.astype(np.float32, copy=False)
    if signal.size > length:
        start = int((signal.size - length) // 2)
        return signal[start : start + length].astype(np.float32, copy=False)
    out = np.zeros(length, dtype=np.float32)
    start = int((length - signal.size) // 2)
    out[start : start + signal.size] = signal.astype(np.float32, copy=False)
    return out


def _pad_values(
    signal: np.ndarray,
    count: int,
    side: str,
    mode: str,
    rng: np.random.Generator,
    noise_pool: list[np.ndarray],
) -> np.ndarray:
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    if mode == "reflect":
        if side == "left":
            values = signal[: max(1, count)][::-1]
        else:
            values = signal[-max(1, count) :][::-1]
        return np.resize(values, count).astype(np.float32)
    if mode == "real_noise" and noise_pool:
        noise = _rng_choice(rng, noise_pool)
        if noise.size < count:
            return np.resize(noise, count).astype(np.float32)
        start = int(rng.integers(0, noise.size - count + 1))
        return noise[start : start + count].astype(np.float32, copy=False)
    return np.zeros(count, dtype=np.float32)


def random_shift(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    max_shift_fraction: float = 0.05,
    padding_mode: str = "zero",
    noise_pool: list[np.ndarray] | None = None,
    min_retained_fraction: float = 0.4,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    length = int(signal.size)
    max_shift = int(round(abs(max_shift_fraction) * length))
    if max_shift <= 0:
        return signal.copy(), labels.copy(), {"family": "temporal_shift", "applied": False, "shift_samples": 0}
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return signal.copy(), labels.copy(), {"family": "temporal_shift", "applied": False, "shift_samples": 0}
    pool = noise_pool or []
    if shift > 0:
        pad = _pad_values(signal, shift, "left", padding_mode, rng, pool)
        out = np.concatenate([pad, signal[: length - shift]])
    else:
        n = abs(shift)
        pad = _pad_values(signal, n, "right", padding_mode, rng, pool)
        out = np.concatenate([signal[n:], pad])
    new_labels, stats = clip_labels(
        labels,
        length,
        offset_samples=float(shift),
        min_retained_fraction=min_retained_fraction,
    )
    return out.astype(np.float32), new_labels, {
        "family": "temporal_shift",
        "applied": True,
        "shift_samples": shift,
        "padding_mode": padding_mode,
        **stats,
    }


def random_crop_rewindow(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    max_crop_fraction: float = 0.10,
    padding_mode: str = "zero",
    noise_pool: list[np.ndarray] | None = None,
    min_retained_fraction: float = 0.4,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    """Take a shorter source window, place it in a fixed output, and clip labels."""

    length = int(signal.size)
    max_crop = int(round(abs(max_crop_fraction) * length))
    if max_crop <= 0:
        return signal.copy(), labels.copy(), {"family": "temporal_crop", "applied": False, "crop_start": 0}
    crop_left = int(rng.integers(0, max_crop + 1))
    crop_right = int(rng.integers(0, max_crop + 1))
    if crop_left + crop_right <= 0 or crop_left + crop_right >= length:
        return signal.copy(), labels.copy(), {"family": "temporal_crop", "applied": False, "crop_start": 0}
    cropped = signal[crop_left : length - crop_right]
    pad_right = length - cropped.size
    pool = noise_pool or []
    pad = _pad_values(signal, pad_right, "right", padding_mode, rng, pool)
    out = np.concatenate([cropped, pad])
    new_labels, stats = clip_labels(
        labels,
        length,
        offset_samples=-float(crop_left),
        min_retained_fraction=min_retained_fraction,
    )
    return out.astype(np.float32), new_labels, {
        "family": "temporal_crop",
        "applied": True,
        "crop_left_samples": int(crop_left),
        "crop_right_samples": int(crop_right),
        "padding_mode": padding_mode,
        **stats,
    }


def random_gain_offset_drift(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    gain_range: tuple[float, float] = (0.7, 1.4),
    offset_std_fraction: float = 0.05,
    drift_amplitude_fraction: float = 0.05,
    min_period_fraction: float = 1.25,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    length = int(signal.size)
    gain = float(rng.uniform(gain_range[0], gain_range[1]))
    base_std = float(np.std(signal) + 1e-8)
    offset = float(rng.uniform(-offset_std_fraction, offset_std_fraction) * base_std)
    amp = float(rng.uniform(-drift_amplitude_fraction, drift_amplitude_fraction) * base_std)
    min_period = max(length * float(min_period_fraction), 1.0)
    period = float(rng.uniform(min_period, min_period * 3.0))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    x = np.arange(length, dtype=np.float32)
    drift = amp * np.sin((2.0 * math.pi * x / period) + phase)
    out = (signal.astype(np.float32) * gain + offset + drift.astype(np.float32)).astype(np.float32)
    return out, labels.copy(), {
        "family": "gain_offset_drift",
        "applied": True,
        "gain": gain,
        "offset": offset,
        "drift_amplitude": amp,
        "drift_period": period,
    }


def _event_mask(labels: LabelArray, length: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for _cid, center, width in labels:
        left = max(0, int(math.floor((float(center) - float(width) / 2.0) * length)))
        right = min(length, int(math.ceil((float(center) + float(width) / 2.0) * length)))
        if right > left:
            mask[left:right] = True
    return mask


def estimate_snr_db(signal: np.ndarray, labels: LabelArray) -> float | None:
    if labels.size == 0:
        return None
    mask = _event_mask(labels, signal.size)
    if not mask.any() or mask.all():
        return None
    event_power = float(np.mean(signal[mask].astype(np.float64) ** 2) + 1e-12)
    bg_power = float(np.mean(signal[~mask].astype(np.float64) ** 2) + 1e-12)
    return 10.0 * math.log10(event_power / bg_power)


def mix_real_noise(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    noise_pool: list[np.ndarray],
    target_snr_bins: dict[str, tuple[float, float]] | None = None,
    bin_weights: dict[str, float] | None = None,
    noise_gain_range: tuple[float, float] = (0.2, 1.0),
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    if not noise_pool:
        return signal.copy(), labels.copy(), {"family": "real_noise_snr", "applied": False, "reason": "empty_noise_pool"}
    length = int(signal.size)
    noise = _rng_choice(rng, noise_pool)
    if noise.size < length:
        noise = np.resize(noise, length)
        noise_start = 0
    else:
        noise_start = int(rng.integers(0, noise.size - length + 1))
        noise = noise[noise_start : noise_start + length]
    noise = noise.astype(np.float32, copy=False)
    noise = noise - float(np.mean(noise))
    pre_snr = estimate_snr_db(signal, labels)
    selected_bin = None
    target_snr = None
    if labels.size > 0 and target_snr_bins:
        names = list(target_snr_bins)
        weights = np.asarray([float((bin_weights or {}).get(name, 1.0)) for name in names], dtype=np.float64)
        weights = weights / max(float(weights.sum()), 1e-12)
        selected_bin = names[int(rng.choice(len(names), p=weights))]
        lo, hi = target_snr_bins[selected_bin]
        target_snr = float(rng.uniform(lo, hi))
        mask = _event_mask(labels, length)
        if mask.any() and (~mask).any():
            event_power = float(np.mean(signal[mask].astype(np.float64) ** 2) + 1e-12)
            desired_noise_power = event_power / (10.0 ** (target_snr / 10.0))
            raw_noise_power = float(np.mean(noise.astype(np.float64) ** 2) + 1e-12)
            noise_gain = math.sqrt(desired_noise_power / raw_noise_power)
        else:
            noise_gain = float(rng.uniform(noise_gain_range[0], noise_gain_range[1]))
    else:
        noise_gain = float(rng.uniform(noise_gain_range[0], noise_gain_range[1]))
    out = (signal.astype(np.float32) + noise.astype(np.float32) * float(noise_gain)).astype(np.float32)
    return out, labels.copy(), {
        "family": "real_noise_snr",
        "applied": True,
        "noise_start": int(noise_start),
        "noise_gain": float(noise_gain),
        "pre_snr_db": pre_snr,
        "post_snr_db": estimate_snr_db(out, labels),
        "target_snr_db": target_snr,
        "target_snr_bin": selected_bin,
    }


def global_time_stretch(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    stretch_range: tuple[float, float] = (0.9, 1.1),
    min_retained_fraction: float = 0.4,
    min_width_samples: float = 4.0,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    length = int(signal.size)
    factor = float(rng.uniform(stretch_range[0], stretch_range[1]))
    new_len = max(2, int(round(length * factor)))
    actual_scale = float(new_len) / float(length)
    src_x = np.linspace(0.0, 1.0, num=length, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=new_len, dtype=np.float64)
    stretched = np.interp(dst_x, src_x, signal.astype(np.float64)).astype(np.float32)
    if new_len >= length:
        crop_start = int((new_len - length) // 2)
        out = stretched[crop_start : crop_start + length]
        offset = -float(crop_start)
    else:
        pad_start = int((length - new_len) // 2)
        out = np.zeros(length, dtype=np.float32)
        out[pad_start : pad_start + new_len] = stretched
        offset = float(pad_start)
    new_labels, stats = clip_labels(
        labels,
        length,
        offset_samples=offset,
        scale=actual_scale,
        min_retained_fraction=min_retained_fraction,
        min_width_samples=min_width_samples,
    )
    return out.astype(np.float32), new_labels, {
        "family": "global_time_stretch",
        "applied": True,
        "stretch_factor": factor,
        "actual_scale": actual_scale,
        "resampled_length": int(new_len),
        **stats,
    }


def add_band_limited_noise(
    signal: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    sampling_frequency_hz: float,
    bands_hz: list[tuple[float, float]] | tuple[tuple[float, float], ...],
    amplitude_fraction: float = 0.03,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    if not bands_hz:
        return signal.copy(), labels.copy(), {"family": "frequency_perturbation", "applied": False, "reason": "no_bands"}
    length = int(signal.size)
    band = tuple(float(x) for x in _rng_choice(rng, list(bands_hz)))
    white = rng.normal(0.0, 1.0, length)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / float(sampling_frequency_hz))
    mask = (freqs >= band[0]) & (freqs < band[1])
    spectrum[~mask] = 0.0
    band_noise = np.fft.irfft(spectrum, n=length).astype(np.float32)
    denom = float(np.std(band_noise) + 1e-8)
    amp = float(np.std(signal) * amplitude_fraction * rng.uniform(0.5, 1.5))
    band_noise = band_noise / denom * amp
    return (signal.astype(np.float32) + band_noise).astype(np.float32), labels.copy(), {
        "family": "frequency_perturbation",
        "applied": True,
        "band_hz": [band[0], band[1]],
        "amplitude": amp,
    }


@dataclass
class EventSnippet:
    signal: np.ndarray
    labels: LabelArray
    class_id: int
    source_id: str
    width_samples: int


def extract_event_snippets(
    items: list[tuple[str, np.ndarray, LabelArray]],
    context_fraction: float = 0.25,
) -> list[EventSnippet]:
    snippets: list[EventSnippet] = []
    for source_id, signal, labels in items:
        length = int(signal.size)
        for cid, center, width in labels:
            left = int(math.floor((float(center) - float(width) / 2.0) * length))
            right = int(math.ceil((float(center) + float(width) / 2.0) * length))
            event_width = max(1, right - left)
            context = int(round(event_width * context_fraction))
            start = max(0, left - context)
            end = min(length, right + context)
            if end <= start:
                continue
            local_labels, _stats = clip_labels(
                np.asarray([[cid, center, width]], dtype=np.float32),
                length,
                offset_samples=-float(start),
                min_retained_fraction=0.95,
            )
            if local_labels.size == 0:
                continue
            local_labels[:, 1] = ((local_labels[:, 1] * length) / max(end - start, 1)).astype(np.float32)
            local_labels[:, 2] = ((local_labels[:, 2] * length) / max(end - start, 1)).astype(np.float32)
            if validate_labels(local_labels):
                continue
            snippets.append(
                EventSnippet(
                    signal=signal[start:end].astype(np.float32, copy=True),
                    labels=local_labels.astype(np.float32, copy=True),
                    class_id=int(round(float(cid))),
                    source_id=source_id,
                    width_samples=event_width,
                )
            )
    return snippets


def paste_event_on_background(
    background: np.ndarray,
    labels: LabelArray,
    rng: np.random.Generator,
    snippets: list[EventSnippet],
    blend_fraction: float = 0.02,
    allow_existing_labels: bool = False,
) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
    if not snippets:
        return background.copy(), labels.copy(), {"family": "event_background_composition", "applied": False, "reason": "no_snippets"}
    if labels.size > 0 and not allow_existing_labels:
        return background.copy(), labels.copy(), {"family": "event_background_composition", "applied": False, "reason": "existing_labels"}
    length = int(background.size)
    snippet = _rng_choice(rng, snippets)
    if snippet.signal.size >= length:
        return background.copy(), labels.copy(), {"family": "event_background_composition", "applied": False, "reason": "snippet_too_long"}
    start = int(rng.integers(0, length - snippet.signal.size + 1))
    out = background.astype(np.float32, copy=True)
    segment = snippet.signal.astype(np.float32, copy=True)
    bg_slice = out[start : start + segment.size]
    edge_count = max(1, min(segment.size // 10, max(snippet.width_samples // 4, 1)))
    if segment.size > edge_count * 2:
        segment_baseline = float(np.mean(np.concatenate([segment[:edge_count], segment[-edge_count:]])))
    else:
        segment_baseline = float(np.min(segment))
    segment = segment - segment_baseline + float(np.median(bg_slice))
    blend = max(1, int(round(snippet.width_samples * blend_fraction)))
    window = np.ones(segment.size, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, blend, dtype=np.float32)
    window[:blend] = np.minimum(window[:blend], ramp)
    window[-blend:] = np.minimum(window[-blend:], ramp[::-1])
    out[start : start + segment.size] = bg_slice * (1.0 - window) + segment * window
    pasted = snippet.labels.copy()
    pasted[:, 1] = (pasted[:, 1] * segment.size + start) / length
    pasted[:, 2] = pasted[:, 2] * segment.size / length
    new_labels = np.concatenate([labels, pasted], axis=0).astype(np.float32)
    return out, new_labels, {
        "family": "event_background_composition",
        "applied": True,
        "donor_source_id": snippet.source_id,
        "pasted_class": snippet.class_id,
        "paste_start": int(start),
        "paste_width": int(segment.size),
        "blend_samples": int(blend),
    }


@dataclass
class AugmentationAudit:
    samples_seen: int = 0
    samples_augmented: int = 0
    invalid_labels: int = 0
    transformed_label_count: int = 0
    clipped_labels: int = 0
    dropped_labels: int = 0
    finite_signals: int = 0
    nonfinite_signals: int = 0
    by_family: dict[str, dict[str, int]] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    duration_bins: dict[str, int] = field(default_factory=dict)
    snr_bins: dict[str, int] = field(default_factory=dict)
    examples: list[dict[str, Any]] = field(default_factory=list)

    def record(self, metadata: dict[str, Any], labels: LabelArray, signal: np.ndarray, max_examples: int = 40) -> None:
        self.samples_seen += 1
        families = metadata.get("transforms", [])
        if families:
            self.samples_augmented += 1
        if np.isfinite(signal).all():
            self.finite_signals += 1
        else:
            self.nonfinite_signals += 1
        self.transformed_label_count += int(labels.shape[0])
        for label in labels:
            cid = str(int(round(float(label[0]))))
            self.class_counts[cid] = self.class_counts.get(cid, 0) + 1
            width = float(label[2])
            if width < 0.02:
                key = "short"
            elif width < 0.10:
                key = "medium"
            elif width < 0.30:
                key = "long"
            else:
                key = "very_long"
            self.duration_bins[key] = self.duration_bins.get(key, 0) + 1
        snr = estimate_snr_db(signal, labels)
        if snr is not None:
            if snr < 0:
                key = "hard_lt_0db"
            elif snr < 6:
                key = "medium_0_6db"
            else:
                key = "easy_ge_6db"
            self.snr_bins[key] = self.snr_bins.get(key, 0) + 1
        for item in families:
            name = str(item.get("family", "unknown"))
            bucket = self.by_family.setdefault(name, {"seen": 0, "applied": 0})
            bucket["seen"] += 1
            if item.get("applied", False):
                bucket["applied"] += 1
            self.clipped_labels += int(item.get("clipped_labels", 0) or 0)
            self.dropped_labels += int(item.get("dropped_labels", 0) or 0)
        self.invalid_labels += len(validate_labels(labels))
        if len(self.examples) < max_examples and families:
            self.examples.append(metadata)

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples_seen": self.samples_seen,
            "samples_augmented": self.samples_augmented,
            "invalid_labels": self.invalid_labels,
            "transformed_label_count": self.transformed_label_count,
            "clipped_labels": self.clipped_labels,
            "dropped_labels": self.dropped_labels,
            "finite_signals": self.finite_signals,
            "nonfinite_signals": self.nonfinite_signals,
            "by_family": self.by_family,
            "class_counts": self.class_counts,
            "duration_bins": self.duration_bins,
            "snr_bins": self.snr_bins,
            "examples": self.examples,
        }


class RawSignalAugmenter:
    """Apply configured train-only raw-signal augmentations deterministically."""

    def __init__(
        self,
        config: dict[str, Any],
        seed: int,
        input_length: int,
        sampling_frequency_hz: float,
        stft_bands_hz: tuple[tuple[float, float], ...],
        noise_pool: list[np.ndarray] | None = None,
        snippets: list[EventSnippet] | None = None,
    ) -> None:
        self.config = config
        self.seed = int(seed)
        self.input_length = int(input_length)
        self.sampling_frequency_hz = float(sampling_frequency_hz)
        self.stft_bands_hz = stft_bands_hz
        self.noise_pool = noise_pool or []
        self.snippets = snippets or []
        self.audit = AugmentationAudit()

    @classmethod
    def from_path(
        cls,
        path: Path | None,
        seed: int,
        input_length: int,
        sampling_frequency_hz: float,
        stft_bands_hz: tuple[tuple[float, float], ...],
        noise_pool: list[np.ndarray] | None = None,
        snippets: list[EventSnippet] | None = None,
    ) -> "RawSignalAugmenter | None":
        config = _load_config(path)
        if not config:
            return None
        if "augmentation" in config and isinstance(config["augmentation"], dict):
            config = config["augmentation"]
        return cls(config, seed, input_length, sampling_frequency_hz, stft_bands_hz, noise_pool, snippets)

    def apply(
        self,
        signal: np.ndarray,
        labels: LabelArray,
        source_id: str,
        augmentation_index: int,
        source_kind: str,
    ) -> tuple[np.ndarray, LabelArray, dict[str, Any]]:
        out = _fit_length(signal.astype(np.float32, copy=False), self.input_length)
        new_labels = labels.astype(np.float32, copy=True)
        rng = np.random.default_rng(stable_seed(self.seed, source_id, augmentation_index))
        metadata: dict[str, Any] = {
            "seed": self.seed,
            "source_id": source_id,
            "augmentation_index": int(augmentation_index),
            "source_kind": source_kind,
            "transforms": [],
        }

        families = [
            ("temporal", self._apply_temporal),
            ("real_noise_snr", self._apply_noise),
            ("gain_offset_drift", self._apply_gain),
            ("composition", self._apply_composition),
            ("duration", self._apply_duration),
            ("frequency", self._apply_frequency),
        ]
        for name, fn in families:
            section = _section(self.config, name)
            if not _enabled(section):
                continue
            if float(rng.random()) > float(section.get("probability", 1.0)):
                continue
            out, new_labels, info = fn(out, new_labels, rng, section, source_kind)
            metadata["transforms"].append(info)

        self.audit.record(metadata, new_labels, out)
        return out.astype(np.float32), new_labels.astype(np.float32), metadata

    def _apply_temporal(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], _source_kind: str):
        if float(rng.random()) < float(section.get("crop_probability", 0.0)):
            return random_crop_rewindow(
                signal,
                labels,
                rng,
                max_crop_fraction=float(section.get("max_crop_fraction", 0.10)),
                padding_mode=str(section.get("padding_mode", "zero")),
                noise_pool=self.noise_pool,
                min_retained_fraction=float(section.get("min_retained_fraction", 0.4)),
            )
        return random_shift(
            signal,
            labels,
            rng,
            max_shift_fraction=float(section.get("max_shift_fraction", section.get("shift_fraction", 0.05))),
            padding_mode=str(section.get("padding_mode", "zero")),
            noise_pool=self.noise_pool,
            min_retained_fraction=float(section.get("min_retained_fraction", 0.4)),
        )

    def _apply_noise(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], _source_kind: str):
        bins_cfg = section.get("target_snr_bins") or {"easy": (10.0, 20.0), "medium": (4.0, 10.0), "hard": (0.0, 4.0)}
        bins = {str(k): (float(v[0]), float(v[1])) for k, v in bins_cfg.items()} if isinstance(bins_cfg, dict) else None
        weights = {str(k): float(v) for k, v in (section.get("target_snr_weights") or {}).items()}
        gain_range = section.get("noise_gain_range", (0.2, 1.0))
        return mix_real_noise(
            signal,
            labels,
            rng,
            self.noise_pool,
            target_snr_bins=bins if bool(section.get("target_snr", True)) else None,
            bin_weights=weights,
            noise_gain_range=(float(gain_range[0]), float(gain_range[1])),
        )

    def _apply_gain(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], _source_kind: str):
        gain_range = section.get("gain_range", (0.7, 1.4))
        return random_gain_offset_drift(
            signal,
            labels,
            rng,
            gain_range=(float(gain_range[0]), float(gain_range[1])),
            offset_std_fraction=float(section.get("offset_std_fraction", 0.05)),
            drift_amplitude_fraction=float(section.get("drift_amplitude_fraction", 0.05)),
            min_period_fraction=float(section.get("min_period_fraction", 1.25)),
        )

    def _apply_composition(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], source_kind: str):
        if source_kind != "background" and not bool(section.get("allow_particle_targets", False)):
            return signal, labels, {"family": "event_background_composition", "applied": False, "reason": "not_background"}
        return paste_event_on_background(
            signal,
            labels,
            rng,
            self.snippets,
            blend_fraction=float(section.get("blend_fraction", 0.02)),
            allow_existing_labels=bool(section.get("allow_existing_labels", False)),
        )

    def _apply_duration(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], _source_kind: str):
        stretch_range = section.get("global_stretch_range", section.get("stretch_range", (0.9, 1.1)))
        return global_time_stretch(
            signal,
            labels,
            rng,
            stretch_range=(float(stretch_range[0]), float(stretch_range[1])),
            min_retained_fraction=float(section.get("min_retained_fraction", 0.4)),
            min_width_samples=float(section.get("min_width_samples", 4.0)),
        )

    def _apply_frequency(self, signal: np.ndarray, labels: LabelArray, rng: np.random.Generator, section: dict[str, Any], _source_kind: str):
        bands = section.get("bands_hz", self.stft_bands_hz)
        bands_tuple = [tuple(float(x) for x in band) for band in bands]
        return add_band_limited_noise(
            signal,
            labels,
            rng,
            self.sampling_frequency_hz,
            bands_tuple,
            amplitude_fraction=float(section.get("amplitude_fraction", 0.03)),
        )
