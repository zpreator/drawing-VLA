"""Small CNN encoder for the 128x128 canvas image."""
from __future__ import annotations

import torch
import torch.nn as nn


class CanvasCNNEncoder(nn.Module):
    """Lightweight CNN mapping a 128x128 canvas to a fixed-dim feature vector.

    Five conv blocks (Conv2d → BatchNorm2d → ReLU → MaxPool2d) halve the
    spatial resolution at each stage: 128 → 64 → 32 → 16 → 8 → 4.
    The 4×4 feature maps are flattened and linearly projected to output_dim.

    Estimated VRAM: ~50 MB for a batch of 32.

    Args:
        in_channels: number of input image channels (3 for RGB)
        output_dim: dimensionality of the output feature vector
    """

    def __init__(self, in_channels: int = 3, output_dim: int = 256) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.encoder = nn.Sequential(
            self._block(in_channels, 32),   # 128 → 64
            self._block(32, 64),            # 64  → 32
            self._block(64, 128),           # 32  → 16
            self._block(128, 256),          # 16  → 8
            self._block(256, 256),          # 8   → 4
        )
        self.proj = nn.Linear(256 * 4 * 4, output_dim)

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of canvas images.

        Args:
            x: float tensor (B, 3, 128, 128) with values in [0, 1]

        Returns:
            Feature tensor of shape (B, output_dim).
        """
        h = self.encoder(x)          # (B, 256, 4, 4)
        h = h.flatten(start_dim=1)   # (B, 4096)
        return self.proj(h)          # (B, output_dim)
