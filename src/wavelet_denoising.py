"""
wavelet_denoising.py
Wavelet thresholding -- particularly effective for transient/burst noise
(like EMG artifacts), since wavelets naturally capture both time AND
frequency localization, unlike a simple bandpass filter.

Core idea:
1. Decompose signal into wavelet coefficients at multiple scales
   (each scale roughly corresponds to a frequency band, but unlike
   FFT, wavelets preserve WHEN in time each frequency occurs).
2. Small coefficients are usually noise; large coefficients usually
   represent real signal structure. Threshold (shrink/zero out) the
   small ones.
3. Reconstruct the signal from the thresholded coefficients.
"""

import numpy as np
import pywt


def wavelet_denoise(signal, wavelet="db4", level=4, threshold_mode="soft"):
    """
    Denoise a 1D signal using wavelet thresholding.

    wavelet: which mother wavelet to use. 'db4' (Daubechies-4) is a
             common, solid default for EEG-like signals.
    level: how many decomposition levels (more levels = coarser scales
           included, useful for capturing slower artifacts too).
    threshold_mode: 'soft' shrinks coefficients smoothly toward zero
                     (generally preferred -- avoids sharp discontinuities
                     that 'hard' thresholding can introduce).
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)

    # Estimate noise level from the finest detail coefficients using
    # the standard robust estimator (median absolute deviation).
    # This is the well-established "universal threshold" (Donoho & Johnstone).
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(signal)))

    # Apply threshold to all detail coefficients (leave approximation,
    # coeffs[0], untouched -- it holds the coarse/slow trend).
    denoised_coeffs = [coeffs[0]] + [
        pywt.threshold(c, value=uthresh, mode=threshold_mode) for c in coeffs[1:]
    ]

    denoised_signal = pywt.waverec(denoised_coeffs, wavelet)

    # waverec can return a signal 1 sample longer/shorter due to padding;
    # trim/pad to match original length exactly.
    if len(denoised_signal) > len(signal):
        denoised_signal = denoised_signal[: len(signal)]
    elif len(denoised_signal) < len(signal):
        denoised_signal = np.pad(denoised_signal, (0, len(signal) - len(denoised_signal)))

    return denoised_signal


if __name__ == "__main__":
    from data_utils import load_data, mix_at_snr

    eeg, eog, emg = load_data()

    clean_epoch = eeg[0]
    noisy_epoch, _ = mix_at_snr(clean_epoch, emg[0], snr_db=0)
    denoised_epoch = wavelet_denoise(noisy_epoch)

    def rmse(a, b):
        return np.sqrt(np.mean((a - b) ** 2))

    print(f"RMSE noisy vs clean    : {rmse(noisy_epoch, clean_epoch):.3f}")
    print(f"RMSE denoised vs clean : {rmse(denoised_epoch, clean_epoch):.3f}")
