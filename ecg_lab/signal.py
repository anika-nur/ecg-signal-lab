"""ECG filtering, quality summaries, and exploratory signal features."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS = 100
_SOS = butter(3, (0.5, 40), btype="bandpass", fs=FS, output="sos")


def filter_ecg(raw: np.ndarray, fs: int = FS) -> np.ndarray:
    """Zero-phase bandpass, input and output shaped (time, 12 leads), in mV."""
    if fs != FS or raw.ndim != 2 or raw.shape[1] != 12 or raw.shape[0] != fs * 10:
        raise ValueError("Expected a 10-second, 12-lead recording sampled at 100 Hz")
    if not np.isfinite(raw).all():
        raise ValueError("Recording contains non-finite samples")
    return sosfiltfilt(_SOS, raw.astype(np.float32), axis=0).astype(np.float32)


def normalize_ecg(filtered: np.ndarray) -> np.ndarray:
    """Per-record, per-lead standardization for the CNN only."""
    x = filtered.T
    center = x.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    return ((x - center) / np.maximum(scale, 1e-4)).astype(np.float32)


def feature_vector(filtered: np.ndarray) -> dict[str, float]:
    """Record-level time and frequency features used by the linear baseline."""
    x = filtered.T
    freqs, psd = welch(x, fs=FS, nperseg=256, axis=1)
    result: dict[str, float] = {}
    bands = ((0.5, 5, "low"), (5, 15, "qrs"), (15, 40, "high"))
    for i, lead in enumerate(LEADS):
        lead_x = x[i]
        prefix = f"{lead}_"
        result[prefix + "std"] = float(np.std(lead_x))
        result[prefix + "iqr"] = float(np.percentile(lead_x, 75) - np.percentile(lead_x, 25))
        result[prefix + "range"] = float(np.ptp(lead_x))
        result[prefix + "mean_abs_diff"] = float(np.mean(np.abs(np.diff(lead_x))))
        result[prefix + "rms"] = float(np.sqrt(np.mean(lead_x**2)))
        for lo, hi, name in bands:
            mask = (freqs >= lo) & (freqs < hi)
            result[prefix + name + "_power"] = float(np.trapezoid(psd[i, mask], freqs[mask]))
    return result


def quality_summary(raw: np.ndarray, filtered: np.ndarray) -> dict[str, float]:
    """Descriptive quality indicators; they are not clinical quality labels."""
    lead_std = raw.std(axis=0)
    freqs, psd = welch(filtered.T, fs=FS, nperseg=256, axis=1)
    high = np.trapezoid(psd[:, (freqs >= 25) & (freqs <= 40)], freqs[(freqs >= 25) & (freqs <= 40)], axis=1)
    total = np.trapezoid(psd[:, (freqs >= 0.5) & (freqs <= 40)], freqs[(freqs >= 0.5) & (freqs <= 40)], axis=1)
    return {
        "flat_leads": int(np.sum(lead_std < 0.01)),
        "max_abs_mv": float(np.max(np.abs(raw))),
        "median_high_frequency_fraction": float(np.median(high / np.maximum(total, 1e-10))),
    }


def approximate_r_peaks(lead_ii: np.ndarray, fs: int = FS) -> np.ndarray:
    """Exploratory peak locations, not validated beat annotations."""
    if len(lead_ii) < fs:
        return np.array([], dtype=int)
    qrs_sos = butter(2, (5, 15), btype="bandpass", fs=fs, output="sos")
    qrs = sosfiltfilt(qrs_sos, lead_ii)
    energy = np.convolve(np.diff(qrs, prepend=qrs[0]) ** 2, np.ones(max(1, int(0.12 * fs))) / max(1, int(0.12 * fs)), mode="same")
    candidate, _ = find_peaks(energy, distance=int(0.30 * fs), prominence=max(float(np.std(energy)) * 0.6, 1e-9))
    aligned = []
    radius = int(0.10 * fs)
    for peak in candidate:
        lo, hi = max(0, peak - radius), min(len(lead_ii), peak + radius + 1)
        aligned.append(lo + int(np.argmax(np.abs(lead_ii[lo:hi]))))
    return np.unique(aligned).astype(int)
