"""
final_comparison_plot.py
The "hero" figure for the project: one representative noisy epoch,
denoised by all four methods, plotted together for direct visual
comparison against the ground truth.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

from data_utils import load_data, mix_at_snr
from classical_filters import apply_classical_pipeline
from ica_denoising import emd_denoise
from wavelet_denoising import wavelet_denoise
from model import EEGDenoiser

FS = 256


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


if __name__ == "__main__":
    eeg, eog, emg = load_data()

    clean = eeg[0]
    noisy, _ = mix_at_snr(clean, emg[0], snr_db=0)

    classical_out = apply_classical_pipeline(noisy)
    emd_out, _, _ = emd_denoise(noisy, fs=FS)
    wavelet_out = wavelet_denoise(noisy)

    model = EEGDenoiser()
    model.load_state_dict(torch.load("../results/cnn_denoiser.pt"))
    model.eval()
    with torch.no_grad():
        scale = noisy.std() + 1e-8
        x = torch.tensor((noisy / scale).astype(np.float32)).view(1, 1, -1)
        cnn_out = model(x).squeeze().numpy() * scale

    results = {
        "Noisy (input)": noisy,
        "Bandpass + notch": classical_out,
        "EMD": emd_out,
        "Wavelet": wavelet_out,
        "CNN autoencoder": cnn_out,
    }

    n_samples = len(clean)
    t = np.arange(n_samples) / FS

    fig, axes = plt.subplots(len(results) + 1, 1, figsize=(10, 12), sharex=True)

    axes[0].plot(t, clean, color="tab:green", linewidth=1.5)
    axes[0].set_title("Clean EEG (ground truth)", fontsize=11)

    colors = ["tab:red", "tab:blue", "tab:orange", "tab:purple", "tab:brown"]
    for ax, (name, signal), color in zip(axes[1:], results.items(), colors):
        ax.plot(t, signal, color=color, linewidth=1)
        error = rmse(signal, clean)
        ax.set_title(f"{name}  (RMSE vs clean: {error:.1f})", fontsize=11)

    for ax in axes:
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time (s)")

    fig.suptitle("EEG Artifact Removal: Method Comparison on a Real Contaminated Epoch", fontsize=13)
    fig.tight_layout()
    fig.savefig("../results/final_method_comparison.png", dpi=150)
    print("Saved final comparison plot to ../results/final_method_comparison.png")
