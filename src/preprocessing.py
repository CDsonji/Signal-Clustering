import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt


def load_zebra_finch(path="data/Zebra_finch_data.mat"):
    """
    Load Zebra_finch_data.mat containing:
      - fs: sampling frequency (Hz)
      - Events: stimulus onset times (ms) and types (1=BOS, 2=Tones, 3=White Noise)
      - RawSig: raw recorded neural signal
    """
    data = loadmat(path)
    fs = float(np.squeeze(data["fs"]))
    raw_sig = np.squeeze(data["RawSig"]).astype(np.float64)
    events = data["Events"]
    return fs, raw_sig, events


def load_spikes_dataset(path="data/Spikes.mat"):
    """
    Load Spikes.mat (460 pre-extracted waveforms x 60 time points).
    Automatically locates the 2D waveform matrix if the key name varies.
    """
    data = loadmat(path)
    # Ignore MATLAB metadata keys
    keys = [k for k in data.keys() if not k.startswith("__")]
    if len(keys) == 0:
        raise ValueError(f"No data variables found in {path}")
    waveforms = np.asarray(data[keys[0]], dtype=np.float64)
    return waveforms, keys[0]


def butterworth_filter(signal, fs, lowcut=250.0, highcut=3000.0, order=4):
    """
    Apply a zero-phase Butterworth filter.
      - If highcut is provided: bandpass [lowcut, highcut] Hz
      - If highcut is None: high-pass at lowcut Hz
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist

    if highcut is not None:
        high = highcut / nyquist
        if high >= 1.0:
            raise ValueError(f"highcut ({highcut} Hz) must be less than Nyquist ({nyquist} Hz).")
        b, a = butter(order, [low, high], btype="band")
    else:
        b, a = butter(order, low, btype="high")

    return filtfilt(b, a, signal)


def zscore_normalize(signal):
    """Normalize signal to zero mean and unit variance."""
    mean = np.mean(signal)
    std = np.std(signal)
    if std == 0:
        return signal - mean
    return (signal - mean) / std


def preprocess_zebra_finch(path="data/Zebra_finch_data.mat", lowcut=250.0, highcut=3000.0, order=4):
    """Full preprocessing pipeline for Zebra_finch_data.mat."""
    fs, raw_sig, events = load_zebra_finch(path)
    filtered = butterworth_filter(raw_sig, fs, lowcut=lowcut, highcut=highcut, order=order)
    normalized = zscore_normalize(filtered)
    return {
        "fs": fs,
        "events": events,
        "raw_signal": raw_sig,
        "filtered_signal": filtered,
        "normalized_signal": normalized,
    }