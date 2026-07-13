"""
visualize_signals.py
Plot clean EEG vs. noisy EEG (mixed at different SNR levels) for both
EOG (eye-blink) and EMG (muscle) contamination — using synthetic data for now.

Once you download the real EEGdenoiseNet .npy files, swap:
    from synthetic_data import generate_clean_eeg, generate_eog_noise, generate_emg_noise
for:
    from data_utils import load_data
and adjust variable names accordingly (see comment at bottom).
"""

import numpy as np
import matplotlib.pyplot as plt
FS = 256  # sampling frequency used in EEGdenoiseNet
from data_utils import mix_at_snr

OUT_DIR = "../results"


def plot_clean_vs_noisy(clean, noise, noise_name, snr_levels=(5, 0, -5), epoch_idx=0, fs=FS):
    """
    Plot one epoch of clean signal alongside versions mixed with noise
    at several SNR levels, so you can see how degradation looks/scales.
    """
    n_samples = clean.shape[1]
    t = np.arange(n_samples) / fs

    fig, axes = plt.subplots(len(snr_levels) + 1, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(t, clean[epoch_idx], color="tab:green")
    axes[0].set_title("Clean EEG (ground truth)")
    axes[0].set_ylabel("Amplitude")

    for ax, snr_db in zip(axes[1:], snr_levels):
        noisy, _ = mix_at_snr(clean[epoch_idx], noise[epoch_idx], snr_db)
        ax.plot(t, noisy, color="tab:red", alpha=0.8)
        ax.set_title(f"Clean + {noise_name} noise @ SNR = {snr_db} dB")
        ax.set_ylabel("Amplitude")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Clean EEG vs. {noise_name}-contaminated EEG at varying SNR", fontsize=13)
    fig.tight_layout()

    out_path = f"{OUT_DIR}/clean_vs_{noise_name.lower()}_snr_comparison.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    from data_utils import load_data
    eeg, eog, emg = load_data()

    plot_clean_vs_noisy(eeg, eog, "EOG", epoch_idx=0)
    plot_clean_vs_noisy(eeg, emg, "EMG", epoch_idx=0)

    # --- To switch to REAL data once downloaded, use instead: ---
    # from data_utils import load_data
    # eeg, eog, emg = load_data()
    # plot_clean_vs_noisy(eeg, eog, "EOG", epoch_idx=0)
    # plot_clean_vs_noisy(eeg, emg, "EMG", epoch_idx=0)
