"""
classical_filters.py
Classical signal-processing denoising: bandpass + notch filtering.

These are the "first line of defense" against noise — fast, simple,
and effective against noise that lives in frequency ranges outside
where real EEG signal lives. They will NOT fully remove EMG (which
overlaps with real high-frequency brain activity like beta/gamma bands),
but they're the essential first step before anything fancier.
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

FS = 256  # sampling frequency (Hz) — matches EEGdenoiseNet


def bandpass_filter(signal, low=0.5, high=45, fs=FS, order=4):
    """
    Standard EEG bandpass: keeps 0.5-45 Hz, which covers delta through
    low-gamma — the range almost all meaningful EEG activity lives in.
    Anything outside this is very likely noise (drift below 0.5 Hz,
    or high-frequency junk above 45 Hz).
    """
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def notch_filter(signal, freq=50, fs=FS, quality=30):
    """
    Removes powerline interference at a specific frequency (50 Hz in
    India/EU, 60 Hz in US). Quality factor controls how narrow the
    notch is — higher Q = narrower notch, less damage to nearby real signal.

    NOTE: EEGdenoiseNet epochs are short lab recordings without strong
    powerline noise, so this mostly matters when you eventually work
    with real hardware recordings — but it's a standard, expected step
    to include and explain.
    """
    nyq = fs / 2
    b, a = iirnotch(freq / nyq, quality)
    return filtfilt(b, a, signal)


def apply_classical_pipeline(signal, fs=FS, powerline_freq=50):
    """Apply bandpass + notch as a single standard preprocessing pipeline."""
    filtered = bandpass_filter(signal, fs=fs)
    filtered = notch_filter(filtered, freq=powerline_freq, fs=fs)
    return filtered


if __name__ == "__main__":
    from data_utils import load_data, mix_at_snr

    eeg, eog, emg = load_data()

    # Take one epoch, mix with EMG noise at 0 dB SNR
    clean_epoch = eeg[0]
    noisy_epoch, _ = mix_at_snr(clean_epoch, emg[0], snr_db=0)

    filtered_epoch = apply_classical_pipeline(noisy_epoch)

    # Simple quantitative check: how much closer to clean did we get?
    def rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    print(f"RMSE before filtering: {rmse(noisy_epoch, clean_epoch):.3f}")
    print(f"RMSE after filtering : {rmse(filtered_epoch, clean_epoch):.3f}")
