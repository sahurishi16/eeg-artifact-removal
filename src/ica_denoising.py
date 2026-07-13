"""
ica_denoising.py
ICA-based artifact removal.

IMPORTANT CONTEXT: True ICA needs MULTIPLE channels (it separates mixed
signals into independent sources, which requires at least as many
channels as sources). EEGdenoiseNet gives single-channel epochs, so
classic multi-channel ICA doesn't directly apply here.

The standard workaround used in single-channel EEG denoising research:
1. Decompose the single-channel signal into components using EMD
   (Empirical Mode Decomposition) instead of ICA -- this splits one
   signal into several "Intrinsic Mode Functions" (IMFs) by oscillation
   frequency, which acts like a single-channel analogue to ICA's
   source separation.
2. Identify which IMFs look like artifacts (e.g., very low-frequency
   IMFs resembling EOG drift, or very high-frequency ones resembling EMG).
3. Remove/attenuate those IMFs and reconstruct the signal from the rest.

This is a well-documented technique (sometimes called EMD-based denoising,
or CEEMDAN when using a more advanced variant) and is the correct,
honest thing to implement and explain -- rather than force-fitting
sklearn's multi-channel FastICA onto single-channel data, which would
not actually work as intended.
"""

import numpy as np
from PyEMD import EMD


def decompose_signal(signal):
    """Decompose a 1D signal into Intrinsic Mode Functions (IMFs) via EMD."""
    emd = EMD()
    imfs = emd(signal)
    return imfs


def imf_dominant_freq(imf, fs):
    """Estimate the dominant frequency of an IMF via FFT peak."""
    freqs = np.fft.rfftfreq(len(imf), 1 / fs)
    spectrum = np.abs(np.fft.rfft(imf))
    return freqs[np.argmax(spectrum)]


def emd_denoise(signal, fs, low_cutoff=1.0, high_cutoff=45.0):
    """
    Remove IMFs whose dominant frequency falls outside the plausible
    EEG range (low_cutoff to high_cutoff Hz) -- these are most likely
    drift/EOG-like (too low) or EMG-like (too high) artifact components.
    Reconstruct signal from the remaining "plausible EEG" IMFs.
    """
    imfs = decompose_signal(signal)

    kept_imfs = []
    removed_info = []
    for i, imf in enumerate(imfs):
        dom_freq = imf_dominant_freq(imf, fs)
        if low_cutoff <= dom_freq <= high_cutoff:
            kept_imfs.append(imf)
        else:
            removed_info.append((i, dom_freq))

    if kept_imfs:
        denoised = np.sum(kept_imfs, axis=0)
    else:
        denoised = signal.copy()  # fallback: nothing removed

    return denoised, imfs, removed_info


if __name__ == "__main__":
    from data_utils import load_data, mix_at_snr

    FS = 256
    eeg, eog, emg = load_data()

    clean_epoch = eeg[0]
    noisy_epoch, _ = mix_at_snr(clean_epoch, eog[0], snr_db=0)

    denoised, imfs, removed = emd_denoise(noisy_epoch, fs=FS)

    def rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    print(f"Number of IMFs extracted: {len(imfs)}")
    print(f"IMFs removed as artifacts (index, dominant freq): {removed}")
    print(f"RMSE noisy vs clean   : {rmse(noisy_epoch, clean_epoch):.3f}")
    print(f"RMSE denoised vs clean: {rmse(denoised, clean_epoch):.3f}")
