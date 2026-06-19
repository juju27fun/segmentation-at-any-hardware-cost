"""Feature extraction primitives for P2 multimodal caches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureConfig:
    sampling_frequency_hz: float = 2_000_000.0
    input_length: int = 16_384
    stft_n_fft: int = 512
    stft_hop_length: int = 64
    stft_bands_hz: tuple[tuple[float, float], ...] = (
        (5_000.0, 10_000.0),
        (10_000.0, 20_000.0),
        (20_000.0, 40_000.0),
        (40_000.0, 80_000.0),
        (80_000.0, 120_000.0),
    )
    clip_sigma: float = 6.0
    epsilon: float = 1.0e-6


class RunningStats:
    """Streaming per-channel mean/std for feature arrays shaped ``(C, L)``."""

    def __init__(self) -> None:
        self.n: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None

    def update(self, features: np.ndarray) -> None:
        if features.ndim != 2:
            raise ValueError(f"expected (C, L), got {features.shape}")
        x = features.astype(np.float64, copy=False)
        batch_n = np.full(x.shape[0], x.shape[1], dtype=np.float64)
        batch_mean = x.mean(axis=1)
        batch_m2 = ((x - batch_mean[:, None]) ** 2).sum(axis=1)
        if self.n is None:
            self.n = batch_n
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        assert self.mean is not None and self.m2 is not None
        delta = batch_mean - self.mean
        total_n = self.n + batch_n
        self.mean = self.mean + delta * batch_n / total_n
        self.m2 = self.m2 + batch_m2 + delta**2 * self.n * batch_n / total_n
        self.n = total_n

    def as_dict(self) -> dict:
        if self.n is None or self.mean is None or self.m2 is None:
            raise RuntimeError("cannot export empty RunningStats")
        var = self.m2 / np.maximum(self.n - 1.0, 1.0)
        std = np.sqrt(np.maximum(var, 1.0e-12))
        return {
            "n_per_channel": self.n.astype(int).tolist(),
            "mean": self.mean.astype(float).tolist(),
            "std": std.astype(float).tolist(),
        }


def robust_clip(signal: np.ndarray, sigma: float) -> np.ndarray:
    med = float(np.median(signal))
    mad = float(np.median(np.abs(signal - med)))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.std(signal) + 1e-12)
    return np.clip(signal, med - sigma * scale, med + sigma * scale).astype(np.float32)


def analytic_signal(signal: np.ndarray) -> np.ndarray:
    n = signal.size
    spectrum = np.fft.fft(signal.astype(np.float64, copy=False))
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * h)


def frame_power(signal: np.ndarray, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_fft = int(cfg.stft_n_fft)
    hop = int(cfg.stft_hop_length)
    if signal.size < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: signal.size] = signal
        signal = padded
    n_frames = 1 + max(0, (signal.size - n_fft) // hop)
    starts = np.arange(n_frames) * hop
    frames = np.stack([signal[s : s + n_fft] for s in starts], axis=0)
    window = np.hanning(n_fft).astype(np.float64)
    spec = np.fft.rfft(frames.astype(np.float64) * window[None, :], axis=1)
    power = spec.real**2 + spec.imag**2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / cfg.sampling_frequency_hz)
    centers = starts.astype(np.float64) + n_fft / 2.0
    return freqs, power, centers


def interp_frames(values: np.ndarray, centers: np.ndarray, length: int) -> np.ndarray:
    if values.size == 1:
        return np.full(length, float(values[0]), dtype=np.float32)
    grid = np.arange(length, dtype=np.float64)
    return np.interp(grid, centers, values, left=values[0], right=values[-1]).astype(np.float32)


def compute_features(signal: np.ndarray, cfg: FeatureConfig) -> tuple[np.ndarray, list[str]]:
    clipped = robust_clip(signal, cfg.clip_sigma)
    analytic = analytic_signal(signal)
    envelope = np.abs(analytic).astype(np.float32)
    log_envelope = np.log(envelope + cfg.epsilon).astype(np.float32)
    envelope_derivative = np.gradient(envelope).astype(np.float32)

    freqs, power, centers = frame_power(signal, cfg)
    total_power = np.maximum(power.sum(axis=1), 1e-12)
    band_features: list[np.ndarray] = []
    band_names: list[str] = []
    for low, high in cfg.stft_bands_hz:
        mask = (freqs >= low) & (freqs < high)
        vals = np.log1p(power[:, mask].sum(axis=1)) if np.any(mask) else np.zeros(power.shape[0])
        band_features.append(interp_frames(vals.astype(np.float32), centers, signal.size))
        band_names.append(f"stft_band_energy_{int(low/1000)}_{int(high/1000)}k")

    centroid_frames = (power * freqs[None, :]).sum(axis=1) / total_power
    bandwidth_frames = np.sqrt(
        np.maximum(
            (power * (freqs[None, :] - centroid_frames[:, None]) ** 2).sum(axis=1) / total_power,
            0.0,
        )
    )
    centroid = interp_frames(centroid_frames.astype(np.float32), centers, signal.size)
    bandwidth = interp_frames(bandwidth_frames.astype(np.float32), centers, signal.size)

    names = [
        "signal",
        "signal_clip",
        "hilbert_envelope",
        "log_hilbert_envelope",
        "envelope_derivative",
        *band_names,
        "spectral_centroid",
        "spectral_bandwidth",
    ]
    features = np.stack(
        [
            signal.astype(np.float32, copy=False),
            clipped,
            envelope,
            log_envelope,
            envelope_derivative,
            *band_features,
            centroid,
            bandwidth,
        ],
        axis=0,
    ).astype(np.float32)
    return features, names


# Backward-compatible private aliases for scripts/tests that imported internals.
_robust_clip = robust_clip
_analytic_signal = analytic_signal
_frame_power = frame_power
_interp_frames = interp_frames
