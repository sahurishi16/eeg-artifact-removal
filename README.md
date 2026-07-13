# EEG Artifact Removal / Signal Denoising

A comparison of classical and learned approaches to removing EOG (eye-blink)
and EMG (muscle) artifacts from EEG signals, built while exploring biosignal
denoising relevant to optical/electrical wearable sensing more broadly.

## Motivation

Real EEG signal is on the order of microvolts, and is easily overwhelmed by
much larger-amplitude noise sources: eye movement (EOG), muscle activity
(EMG), motion, and electrode drift. Any downstream use of the signal
(classification, monitoring, biofeedback) depends on first separating real
neural signal from these contaminants. This project implements and compares
four denoising strategies, from simple classical filtering up to a learned
CNN-based approach, and evaluates each on both **accuracy** (how close to
the true clean signal) and **latency** (whether it could run in a real-time,
resource-constrained setting, as a wearable device would require).

## Dataset

[EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet) — provides
matched clean EEG, EOG-noise, and EMG-noise epochs (512 samples @ 256 Hz,
i.e. 2-second windows), specifically built for this kind of denoising
benchmark. Noisy training/test signals are synthesized by mixing clean EEG
with EOG or EMG noise at a controlled SNR (using RMS-based scaling — see
`data_utils.py`), which is the standard approach used in the EEGdenoiseNet
paper and related literature.

## Methods implemented

1. **Bandpass + notch filtering** (`classical_filters.py`) — removes noise
   outside the standard EEG frequency range (0.5–45 Hz) and powerline
   interference (50 Hz). Fast, but limited: noise that overlaps in frequency
   with real EEG activity (as EMG often does) can't be separated this way.

2. **EMD decomposition** (`ica_denoising.py`) — a single-channel analogue to
   ICA. True ICA requires multiple channels to separate independent sources;
   since this dataset provides single-channel epochs, Empirical Mode
   Decomposition is used instead to split the signal into oscillation-based
   components, discarding ones outside plausible EEG frequency ranges.

3. **Wavelet thresholding** (`wavelet_denoising.py`) — decomposes the signal
   using a Daubechies-4 wavelet and shrinks small coefficients (assumed to be
   noise) using the standard universal threshold (Donoho & Johnstone).
   Effective against transient, burst-like noise such as EMG, since wavelets
   localize in both time and frequency.

4. **CNN autoencoder** (`model.py`, `train_cnn_denoiser.py`) — a small 1D
   convolutional autoencoder trained directly on (noisy, clean) pairs to
   learn the denoising mapping. Trained on 4000 synthetic pairs (random
   EEG epochs mixed with random EOG/EMG noise at random SNR in [-7, 2] dB),
   30 epochs, CPU-only.

## Results

Evaluated on real EEGdenoiseNet epochs contaminated with EMG noise at 0 dB SNR:

| Method | RMSE (denoised) | Improvement vs. noisy | Mean latency/epoch | Real-time margin |
|---|---|---|---|---|
| Noisy (no processing) | 185.7 | — | — | — |
| Bandpass + notch | 162.8 | ~12% | 0.70 ms | 2862x |
| EMD | 160.3 | ~14% | 12.63 ms | 158x |
| Wavelet thresholding | 142.9 | ~23% | 0.28 ms | 7175x |
| **CNN autoencoder** | **112.7** | **~39%** | 1.26 ms | 1590x |

*(Real-time budget: 2000 ms/epoch, since each epoch represents 2s of signal
at 256 Hz. All four methods comfortably meet this budget on a standard
laptop CPU — though actual wearable hardware would need separate
benchmarking, since embedded chips are far less powerful.)*

**Key findings:**
- Classical filtering alone can only partially remove EMG noise, since it
  overlaps in frequency with real EEG activity — a fundamental limitation,
  not an implementation issue.
- Wavelet thresholding outperforms both classical filtering and EMD,
  consistent with its strength at handling noise that's localized in time
  (bursty, like EMG) rather than confined to a specific frequency band.
- The CNN autoencoder achieves the best accuracy by a clear margin (~39% vs.
  ~23% for the next-best method) while remaining comfortably fast enough for
  real-time use — here, the best-accuracy method also happens to be fast,
  though that won't always hold true in general.
- No overfitting was observed during CNN training (train/val loss tracked
  closely throughout).

See `results/final_method_comparison.png` for a direct visual comparison of
all methods on one contaminated epoch.

## Relevance to wearable biosignal sensing

While this project uses EEG (electrical brain activity) rather than the
optical/blood-flow sensing used in devices like Temple, the core engineering
challenges are shared across biosignal wearables: separating true
physiological signal from motion, electrode/contact, and physiological noise
(heartbeat, muscle activity) in a way that's both accurate and fast enough
to run continuously on constrained hardware. The preprocessing pipeline here
— filtering, artifact-component removal, learned denoising, real-time
latency validation — reflects that general pattern.

## Project structure

```
eeg-denoising/
├── data/                          # EEGdenoiseNet .npy files (not included, download separately)
├── src/
│   ├── data_utils.py               # data loading, SNR-based noise mixing
│   ├── synthetic_data.py           # synthetic EEG/EOG/EMG generator (fallback/testing)
│   ├── classical_filters.py        # bandpass + notch filtering
│   ├── ica_denoising.py            # EMD-based single-channel denoising
│   ├── wavelet_denoising.py        # wavelet thresholding
│   ├── model.py                    # CNN autoencoder architecture
│   ├── train_cnn_denoiser.py       # training script
│   ├── benchmark_latency.py        # real-time latency comparison
│   └── final_comparison_plot.py    # hero visualization
└── results/                        # generated plots, trained model weights
```

## Limitations & future work

- Trained/evaluated primarily on EMG-contaminated epochs; EOG-specific
  results were not benchmarked as thoroughly and would be a natural next step.
- CNN was trained on synthetically mixed pairs rather than naturally
  co-occurring noisy recordings — a reasonable and standard approach, but
  real-world artifact patterns may differ somewhat.
- Latency was measured on laptop CPU, not target wearable hardware; edge
  deployment (e.g. quantization, ONNX export, testing on a Raspberry Pi or
  similar constrained device) would be a natural extension to validate
  real-world feasibility more concretely.
