import numpy as np
from scipy.signal import find_peaks


def detect_spikes(signal, fs, height_std_mult=3.0, min_distance_ms=1.0):
    """
    Detect spike peaks using:
      minPeakHeight   = height_std_mult * std(signal)
      minPeakDistance = (fs / 1000) * min_distance_ms
    """
    min_peak_height = height_std_mult * np.std(signal)
    min_peak_distance = max(1, int(round((fs / 1000.0) * min_distance_ms)))

    peaks, properties = find_peaks(
        signal,
        height=min_peak_height,
        distance=min_peak_distance,
    )
    return peaks, properties, min_peak_height, min_peak_distance


def extract_waveforms(signal, peaks, window_size=30):
    """
    Extract a window of `window_size` samples around each detected peak.
    Peaks too close to the signal boundaries are discarded.

    Returns:
      waveforms: shape (N_valid, window_size)
      valid_peaks: peak indices corresponding to each extracted waveform
    """
    half_before = window_size // 2
    half_after = window_size - half_before
    n_samples = len(signal)

    valid_peaks = []
    waveforms = []

    for p in peaks:
        start = p - half_before
        end = p + half_after
        if start >= 0 and end <= n_samples:
            waveforms.append(signal[start:end])
            valid_peaks.append(p)

    return np.asarray(waveforms, dtype=np.float64), np.asarray(valid_peaks, dtype=int)


def pca_2d(X):
    """
    Project data matrix X (N, D) onto its first 2 principal components using SVD.

    Returns:
      X_2d: shape (N, 2)
      explained_variance_ratio: shape (2,)
      components: shape (2, D)
    """
    X = np.asarray(X, dtype=np.float64)
    X_centered = X - np.mean(X, axis=0, keepdims=True)

    _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
    n_samples = X.shape[0]
    variances = (s ** 2) / max(n_samples - 1, 1)
    total_var = np.sum(variances)
    explained_ratio = (variances[:2] / total_var) if total_var > 0 else np.zeros(2)

    components = vt[:2]
    X_2d = X_centered @ components.T
    return X_2d, explained_ratio, components