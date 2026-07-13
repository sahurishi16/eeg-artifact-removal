"""
model.py
A small 1D CNN autoencoder for EEG denoising.

Architecture idea:
- Encoder: series of Conv1d layers that compress the 512-sample signal
  into a lower-dimensional latent representation, learning to discard
  noise-like patterns while keeping signal-like structure.
- Decoder: mirrors the encoder using ConvTranspose1d to reconstruct
  a clean-looking 512-sample signal from that representation.

Kept deliberately small (few layers, few channels) so it trains
reasonably fast on CPU -- appropriate for a 512-sample 1D signal,
not an overkill deep network.
"""

import torch
import torch.nn as nn


class EEGDenoiser(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder: 1 -> 16 -> 32 channels, downsampling via stride=2
        self.enc1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),  # 512 -> 256
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),  # 256 -> 128
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Decoder: mirrors the encoder, upsampling back to 512
        self.dec2 = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=7, stride=2, padding=3, output_padding=1),  # 128 -> 256
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose1d(16, 1, kernel_size=7, stride=2, padding=3, output_padding=1),  # 256 -> 512
        )

    def forward(self, x):
        # x shape: (batch, 1, 512)
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.bottleneck(x)
        x = self.dec2(x)
        x = self.dec1(x)
        return x


if __name__ == "__main__":
    # Quick shape sanity check
    model = EEGDenoiser()
    dummy_input = torch.randn(4, 1, 512)  # batch of 4 epochs
    output = model(dummy_input)
    print(f"Input shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == dummy_input.shape, "Output shape must match input shape!"
    print("Shape check passed.")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {n_params:,}")
