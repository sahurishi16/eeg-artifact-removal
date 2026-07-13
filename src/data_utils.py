"""
data_utils.py
Load EEGdenoiseNet data, explore clean vs noise signals,
and mix them at controlled SNR levels to create training pairs.

Dataset source: https://github.com/ncclabsustech/EEGdenoiseNet
Place EEG_all_epochs.npy, EOG_all_epochs.npy, EMG_all_epochs.npy in ../data/
"""

import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_data():
    """Load clean EEG and noise (EOG, EMG) arrays."""
    eeg = np.load(os.path.join(DATA_DIR, "EEG_all_epochs.npy"))
    eog = np.load(os.path.join(DATA_DIR, "EOG_all_epochs.npy"))
    emg = np.load(os.path.join(DATA_DIR, "EMG_all_epochs.npy"))
    return eeg, eog, emg


def rms(signal):
    """Root mean square of a signal — used to scale noise to a target SNR."""
    return np.sqrt(np.mean(signal ** 2))


def mix_at_snr(clean, noise, snr_db):
    """
    Mix clean signal with noise at a specified SNR (in dB).

    SNR_dB = 20 * log10(RMS_signal / RMS_noise)
    We rescale the noise to hit the target SNR, then add it to clean signal.
    """
    clean_rms = rms(clean)
    noise_rms = rms(noise)

    # Desired noise RMS to achieve target SNR
    target_noise_rms = clean_rms / (10 ** (snr_db / 20))

    # Scale factor to apply to noise
    scale = target_noise_rms / (noise_rms + 1e-12)
    scaled_noise = noise * scale

    noisy_signal = clean + scaled_noise
    return noisy_signal, scaled_noise


def explore_dataset():
    """Print basic stats about the dataset so you understand its shape/scale."""
    eeg, eog, emg = load_data()

    print("=== Dataset shapes ===")
    print(f"Clean EEG : {eeg.shape}")
    print(f"EOG noise : {eog.shape}")
    print(f"EMG noise : {emg.shape}")

    print("\n=== Value ranges (helps sanity-check units) ===")
    print(f"EEG  min/max/mean/std: {eeg.min():.3f} / {eeg.max():.3f} / {eeg.mean():.3f} / {eeg.std():.3f}")
    print(f"EOG  min/max/mean/std: {eog.min():.3f} / {eog.max():.3f} / {eog.mean():.3f} / {eog.std():.3f}")
    print(f"EMG  min/max/mean/std: {emg.min():.3f} / {emg.max():.3f} / {emg.mean():.3f} / {emg.std():.3f}")

    return eeg, eog, emg


if __name__ == "__main__":
    explore_dataset()
