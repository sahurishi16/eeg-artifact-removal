"""
visualize_classical_filtering.py
Compare clean vs. noisy vs. classically-filtered EEG signal.
Also independently validates the notch filter using a synthetic
50 Hz powerline spike (since EEGdenoiseNet epochs don't contain
real powerline noise, we prove the notch filter works using a
controlled synthetic test — good practice: test each component
in isolation before trusting it in the full pipeline).
"""

import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data, mix_at_snr
from classical_filters import apply_classical_pipeline, bandpass_filter, notch_filter, FS

OUT_DIR = "../results"


def plot_filtering_comparison(clean, noisy, filtered, fs=FS, title="Classical Filtering: Before vs After"):
    n_samples = len(clean)
    t = np.arange(n_samples) / fs

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(t, clean, color="tab:green")
    axes[0].set_title("Clean EEG (ground truth)")

    axes[1].plot(t, noisy, color="tab:red")
    axes[1].set_title("Noisy EEG (EMG-contaminated, 0 dB SNR)")

    axes[2].plot(t, filtered, color="tab:blue")
    axes[2].set_title("After bandpass + notch filtering")

    for ax in axes:
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()

    out_path = f"{OUT_DIR}/classical_filtering_comparison.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    plt.close(fig)


def validate_notch_filter(fs=FS, duration=2, powerline_freq=50):
    """
    Synthetic test: create a clean sine wave at 10 Hz (fake 'EEG alpha'),
    add a strong 50 Hz powerline spike, then show the notch filter
    removes the 50 Hz component while preserving the 10 Hz signal.
    """
    t = np.arange(0, duration, 1 / fs)
    clean_10hz = np.sin(2 * np.pi * 10 * t)
    powerline_noise = 1.5 * np.sin(2 * np.pi * powerline_freq * t)
    contaminated = clean_10hz + powerline_noise

    filtered = notch_filter(contaminated, freq=powerline_freq, fs=fs)

    # FFT to show frequency content before/after
    freqs = np.fft.rfftfreq(len(t), 1 / fs)
    fft_before = np.abs(np.fft.rfft(contaminated))
    fft_after = np.abs(np.fft.rfft(filtered))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(freqs, fft_before, color="tab:red")
    axes[0].set_title("Frequency spectrum BEFORE notch filter (50 Hz spike visible)")
    axes[0].set_xlim(0, 80)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude")

    axes[1].plot(freqs, fft_after, color="tab:blue")
    axes[1].set_title("Frequency spectrum AFTER notch filter (50 Hz spike removed)")
    axes[1].set_xlim(0, 80)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")

    fig.tight_layout()
    out_path = f"{OUT_DIR}/notch_filter_validation.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    eeg, eog, emg = load_data()

    clean_epoch = eeg[0]
    noisy_epoch, _ = mix_at_snr(clean_epoch, emg[0], snr_db=0)
    filtered_epoch = apply_classical_pipeline(noisy_epoch)

    plot_filtering_comparison(clean_epoch, noisy_epoch, filtered_epoch)
    validate_notch_filter()
