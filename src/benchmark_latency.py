"""
benchmark_latency.py
Simulates real-time constraints: for a wearable device, each 2-second
epoch (512 samples @ 256 Hz) must be processed within its own 2-second
window to keep up with incoming data. This script measures how long
each denoising method takes per epoch, and checks whether it could
plausibly run in real time on this basis.

NOTE: this measures CPU latency on whatever machine you run it on --
your laptop is obviously far more powerful than an actual wearable's
onboard chip, so treat these numbers as a RELATIVE comparison between
methods, not a claim that any of them would run this fast on real
wearable hardware. That distinction is worth stating explicitly in
your report -- it shows you understand the deployment gap.
"""

import time
import numpy as np
import torch

from data_utils import load_data, mix_at_snr
from classical_filters import apply_classical_pipeline
from ica_denoising import emd_denoise
from wavelet_denoising import wavelet_denoise
from model import EEGDenoiser

FS = 256
EPOCH_DURATION_SEC = 512 / FS  # 2.0 seconds -- the real-time budget per epoch
N_TRIALS = 50  # number of epochs to average timing over


def benchmark_classical(noisy_epochs):
    times = []
    for epoch in noisy_epochs:
        start = time.perf_counter()
        _ = apply_classical_pipeline(epoch)
        times.append(time.perf_counter() - start)
    return times


def benchmark_emd(noisy_epochs):
    times = []
    for epoch in noisy_epochs:
        start = time.perf_counter()
        _ = emd_denoise(epoch, fs=FS)
        times.append(time.perf_counter() - start)
    return times


def benchmark_wavelet(noisy_epochs):
    times = []
    for epoch in noisy_epochs:
        start = time.perf_counter()
        _ = wavelet_denoise(epoch)
        times.append(time.perf_counter() - start)
    return times


def benchmark_cnn(noisy_epochs, model):
    model.eval()
    times = []
    with torch.no_grad():
        for epoch in noisy_epochs:
            scale = epoch.std() + 1e-8
            x = torch.tensor(epoch / scale, dtype=torch.float32).view(1, 1, -1)
            start = time.perf_counter()
            _ = model(x)
            times.append(time.perf_counter() - start)
    return times


def summarize(name, times, budget_sec=EPOCH_DURATION_SEC):
    times_ms = np.array(times) * 1000
    mean_ms = times_ms.mean()
    max_ms = times_ms.max()
    budget_ms = budget_sec * 1000
    realtime_factor = budget_ms / mean_ms  # how many times faster than needed
    feasible = "YES" if max_ms < budget_ms else "NO (worst case exceeds budget)"

    print(f"{name:35s} | mean: {mean_ms:8.3f} ms | max: {max_ms:8.3f} ms | "
          f"{realtime_factor:7.1f}x real-time | real-time feasible: {feasible}")

    return {"name": name, "mean_ms": mean_ms, "max_ms": max_ms, "realtime_factor": realtime_factor}


if __name__ == "__main__":
    print("Loading data...")
    eeg, eog, emg = load_data()

    print(f"Preparing {N_TRIALS} noisy test epochs (EMG-contaminated, 0 dB SNR)...")
    rng = np.random.default_rng(123)
    idx = rng.integers(0, len(eeg), N_TRIALS)
    noisy_epochs = []
    for i in idx:
        emg_idx = rng.integers(0, len(emg))
        noisy, _ = mix_at_snr(eeg[i], emg[emg_idx], snr_db=0)
        noisy_epochs.append(noisy.astype(np.float32))

    print("Loading trained CNN model...")
    model = EEGDenoiser()
    model.load_state_dict(torch.load("../results/cnn_denoiser.pt"))

    print(f"\nReal-time budget per epoch: {EPOCH_DURATION_SEC * 1000:.0f} ms "
          f"(each epoch represents {EPOCH_DURATION_SEC:.1f}s of signal at {FS} Hz)\n")

    results = []
    print("Benchmarking classical filtering...")
    results.append(summarize("Bandpass + notch filtering", benchmark_classical(noisy_epochs)))

    print("Benchmarking EMD (single-channel ICA-analogue)...")
    results.append(summarize("EMD decomposition", benchmark_emd(noisy_epochs)))

    print("Benchmarking wavelet thresholding...")
    results.append(summarize("Wavelet thresholding", benchmark_wavelet(noisy_epochs)))

    print("Benchmarking CNN autoencoder...")
    results.append(summarize("CNN autoencoder", benchmark_cnn(noisy_epochs, model)))

    # Plot comparison
    import matplotlib.pyplot as plt

    names = [r["name"] for r in results]
    means = [r["mean_ms"] for r in results]
    budget = EPOCH_DURATION_SEC * 1000

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, means, color=["tab:blue", "tab:orange", "tab:green", "tab:red"])
    ax.axhline(budget, color="black", linestyle="--", label=f"Real-time budget ({budget:.0f} ms/epoch)")
    ax.set_yscale("log")
    ax.set_ylabel("Mean processing time per epoch (ms, log scale)")
    ax.set_title("Denoising Method Latency vs. Real-Time Budget")
    ax.legend()
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("../results/latency_comparison.png", dpi=150)
    print("\nSaved plot to ../results/latency_comparison.png")
