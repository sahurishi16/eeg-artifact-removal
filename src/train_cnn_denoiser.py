"""
train_cnn_denoiser.py
Build noisy/clean training pairs from EEGdenoiseNet data, train the
1D CNN autoencoder, and evaluate against the classical methods.

Approach for building training pairs (standard in EEG denoising papers,
including the original EEGdenoiseNet paper):
- Randomly pair clean EEG epochs with EOG or EMG noise epochs
- Mix at a randomly chosen SNR within a realistic range (-7 to 2 dB)
- This creates a large, varied set of (noisy, clean) pairs from a
  modest number of base epochs

Normalization: each pair is scaled by the clean epoch's own std, so
noise-to-signal ratio is preserved while keeping values in a similar
numeric range across epochs (helps training stability). RMSE is
converted back to original units for fair comparison with classical
methods.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from data_utils import load_data, mix_at_snr
from model import EEGDenoiser

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class EEGDenoisingDataset(Dataset):
    """
    Generates (noisy, clean) pairs on the fly by randomly combining
    clean EEG epochs with EOG/EMG noise at random SNR levels.
    """

    def __init__(self, eeg, eog, emg, n_samples=4000, snr_range=(-7, 2)):
        self.eeg = eeg
        self.eog = eog
        self.emg = emg
        self.n_samples = n_samples
        self.snr_range = snr_range

        rng = np.random.default_rng(SEED)
        # Pre-generate fixed random choices so dataset is reproducible
        self.eeg_idx = rng.integers(0, len(eeg), n_samples)
        self.noise_type = rng.integers(0, 2, n_samples)  # 0 = EOG, 1 = EMG
        self.eog_idx = rng.integers(0, len(eog), n_samples)
        self.emg_idx = rng.integers(0, len(emg), n_samples)
        self.snrs = rng.uniform(snr_range[0], snr_range[1], n_samples)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, i):
        clean = self.eeg[self.eeg_idx[i]].astype(np.float32)
        noise = (
            self.eog[self.eog_idx[i]] if self.noise_type[i] == 0 else self.emg[self.emg_idx[i]]
        ).astype(np.float32)

        noisy, _ = mix_at_snr(clean, noise, self.snrs[i])

        # Normalize both by clean signal's own std (preserves relative noise level)
        scale = clean.std() + 1e-8
        clean_norm = clean / scale
        noisy_norm = noisy / scale

        return (
            torch.tensor(noisy_norm, dtype=torch.float32).unsqueeze(0),  # (1, 512)
            torch.tensor(clean_norm, dtype=torch.float32).unsqueeze(0),
            torch.tensor(scale, dtype=torch.float32),
        )


def train_model(model, train_loader, val_loader, epochs=30, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for noisy, clean, _ in train_loader:
            optimizer.zero_grad()
            output = model(noisy)
            loss = criterion(output, clean)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for noisy, clean, _ in val_loader:
                output = model(noisy)
                loss = criterion(output, clean)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch+1:2d}/{epochs} | train_loss: {train_loss:.5f} | val_loss: {val_loss:.5f}")

    return history


def evaluate_rmse_original_scale(model, val_loader):
    """Compute RMSE in ORIGINAL signal units (undo normalization) for fair
    comparison against the classical methods' RMSE numbers."""
    model.eval()
    all_rmse = []
    with torch.no_grad():
        for noisy, clean, scale in val_loader:
            output = model(noisy)
            # Undo normalization
            output_orig = output.squeeze(1) * scale.unsqueeze(1)
            clean_orig = clean.squeeze(1) * scale.unsqueeze(1)
            rmse = torch.sqrt(torch.mean((output_orig - clean_orig) ** 2, dim=1))
            all_rmse.extend(rmse.numpy().tolist())
    return np.mean(all_rmse)


if __name__ == "__main__":
    print("Loading data...")
    eeg, eog, emg = load_data()

    print("Building dataset...")
    full_dataset = EEGDenoisingDataset(eeg, eog, emg, n_samples=4000)

    n_val = int(0.2 * len(full_dataset))
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

    train_loader  = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    print(f"Train samples: {n_train} | Val samples: {n_val}")

    model = EEGDenoiser()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    print("\nStarting training (CPU) -- this should take a few minutes...\n")
    history = train_model(model, train_loader, val_loader, epochs=30)

    rmse_original_scale = evaluate_rmse_original_scale(model, val_loader)
    print(f"\nFinal CNN RMSE (original signal units, avg over val set): {rmse_original_scale:.3f}")

    # Save the trained model
    torch.save(model.state_dict(), "../results/cnn_denoiser.pt")
    print("Model saved to ../results/cnn_denoiser.pt")

    # Save training curve
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train loss")
    plt.plot(history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (normalized scale)")
    plt.title("CNN Denoiser Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../results/cnn_training_curve.png", dpi=150)
    print("Training curve saved to ../results/cnn_training_curve.png")
