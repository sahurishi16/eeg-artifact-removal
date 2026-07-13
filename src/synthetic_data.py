"""
synthetic_data.py
Generates synthetic clean EEG + EOG/EMG-like noise so you can build and test
your pipeline TODAY, before/while you download the real EEGdenoiseNet data.

Not a substitute for real data in your final results, but great for:
- Testing your code works end-to-end
- Understanding signal characteristics interactively
- Having a "known ground truth ablation" you can mention in your README
"""

import numpy as np

FS = 256  # sampling frequency in Hz (typical for EEG datasets)
DURATION = 2  # seconds per epoch
N_SAMPLES = FS * DURATION


def generate_clean_eeg(n_epochs=200, fs=FS, n_samples=N_SAMPLES, seed=42):
    """
    Simulate clean EEG as a sum of sinusoids across the classic bands
    (delta, theta, alpha, beta, gamma) with random phase/amplitude per epoch,
    plus a bit of pink noise (1/f), which real EEG background activity resembles.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs

    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45),
    }

    eeg = np.zeros((n_epochs, n_samples))
    for i in range(n_epochs):
        signal = np.zeros(n_samples)
        for low, high in bands.values():
            freq = rng.uniform(low, high)
            amp = rng.uniform(0.5, 2.0)
            phase = rng.uniform(0, 2 * np.pi)
            signal += amp * np.sin(2 * np.pi * freq * t + phase)

        # Add mild pink-ish noise (background brain activity)
        pink = np.cumsum(rng.normal(0, 0.1, n_samples))
        pink -= pink.mean()
        signal += pink * 0.3

        eeg[i] = signal

    return eeg


def generate_eog_noise(n_epochs=200, fs=FS, n_samples=N_SAMPLES, seed=1):
    """
    Simulate eye-blink artifacts: large, slow, occasional spikes
    (low frequency, high amplitude) — mimics EOG contamination.
    """
    rng = np.random.default_rng(seed)
    noise = np.zeros((n_epochs, n_samples))
    for i in range(n_epochs):
        sig = np.zeros(n_samples)
        n_blinks = rng.integers(1, 3)
        for _ in range(n_blinks):
            center = rng.integers(0, n_samples)
            width = int(fs * 0.15)  # ~150ms blink
            amp = rng.uniform(5, 15)  # much larger than EEG amplitude
            idx = np.arange(n_samples)
            blink_shape = amp * np.exp(-0.5 * ((idx - center) / (width / 2)) ** 2)
            sig += blink_shape
        noise[i] = sig
    return noise


def generate_emg_noise(n_epochs=200, fs=FS, n_samples=N_SAMPLES, seed=2):
    """
    Simulate muscle artifacts: high-frequency, irregular bursts of noise.
    """
    rng = np.random.default_rng(seed)
    noise = np.zeros((n_epochs, n_samples))
    for i in range(n_epochs):
        # High-frequency broadband noise, bursty in amplitude
        raw = rng.normal(0, 1, n_samples)
        envelope = np.abs(np.sin(np.linspace(0, rng.uniform(3, 8) * np.pi, n_samples)))
        sig = raw * envelope * rng.uniform(2, 6)
        noise[i] = sig
    return noise


if __name__ == "__main__":
    eeg = generate_clean_eeg()
    eog = generate_eog_noise()
    emg = generate_emg_noise()
    print(f"Synthetic EEG shape: {eeg.shape}")
    print(f"Synthetic EOG shape: {eog.shape}")
    print(f"Synthetic EMG shape: {emg.shape}")
