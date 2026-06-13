"""Top-level π0-style VLA: frozen PaliGemma 2 + diffusion action head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .paligemma_encoder import PaliGemmaEncoder
from .diffusion_head import DiffusionActionHead


class PiZeroVLA(nn.Module):
    """π0-style drawing VLA.

    PaliGemma (frozen) handles vision + language understanding.
    DiffusionActionHead (trainable) denoises a full trajectory conditioned
    on the PaliGemma context.

    Trajectory format: (T_max, 3) float32 where each row is
        (x_norm ∈ [0,1], y_norm ∈ [0,1], pen ∈ {0.0, 1.0})

    Args:
        context_dim:  shared embedding dimension between encoder and head.
        t_max:        maximum trajectory length (steps).
        hidden_dim:   diffusion head MLP hidden width.
        noise_steps:  DDPM timesteps T.
        ddim_steps:   DDIM inference steps.
        paligemma_id: HuggingFace model ID for PaliGemma.
    """

    def __init__(
        self,
        context_dim: int = 256,
        t_max: int = 100,
        hidden_dim: int = 512,
        noise_steps: int = 100,
        ddim_steps: int = 20,
        paligemma_id: str = "google/paligemma2-3b-pt-224",
    ) -> None:
        super().__init__()
        self.t_max = t_max
        self.ddim_steps = ddim_steps

        self.encoder = PaliGemmaEncoder(
            context_dim=context_dim,
            model_id=paligemma_id,
        )
        self.head = DiffusionActionHead(
            t_max=t_max,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            noise_steps=noise_steps,
        )

    def forward(
        self,
        images: list[Image.Image],
        instructions: list[str],
        trajectory: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Training forward pass — computes diffusion MSE loss.

        Randomly samples a diffusion timestep, corrupts the trajectory, asks
        the head to predict the clean trajectory, and returns masked MSE loss.

        Args:
            images:       list of B PIL canvas images (partial drawings).
            instructions: list of B instruction strings.
            trajectory:   (B, T_max, 3) ground-truth continuous trajectory.
            mask:         (B, T_max) bool — True for real steps, False for padding.

        Returns:
            scalar loss tensor
        """
        context = self.encoder(images, instructions)          # (B, context_dim)

        B = trajectory.shape[0]
        t = torch.randint(0, self.head.noise_steps, (B,), device=trajectory.device)
        noisy, _ = self.head.add_noise(trajectory, t)

        pred = self.head(noisy, t, context)                   # (B, T_max, 3)

        # MSE only on real (non-padded) steps
        loss = F.mse_loss(pred[mask], trajectory[mask])
        return loss

    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        instruction: str,
        ddim_steps: int | None = None,
    ) -> list[tuple[float, float, bool]]:
        """Single-shot inference: image + instruction → full trajectory.

        Args:
            image:       PIL canvas image (partial drawing from camera or SimCanvas).
            instruction: natural language instruction, e.g. "complete the square".
            ddim_steps:  override default DDIM steps.

        Returns:
            List of (x_norm, y_norm, pen_down) tuples. x/y in [0,1].
            Caller converts to mm via bin_to_mm or direct scaling.
        """
        steps = ddim_steps or self.ddim_steps
        context = self.encoder([image], [instruction])        # (1, context_dim)
        traj = self.head.ddim_sample(context, ddim_steps=steps)  # (1, T_max, 3)
        traj = traj[0].cpu().float()                          # (T_max, 3)

        actions = []
        for x_norm, y_norm, pen_raw in traj.tolist():
            x_norm = float(max(0.0, min(1.0, x_norm)))
            y_norm = float(max(0.0, min(1.0, y_norm)))
            pen_down = pen_raw > 0.5
            actions.append((x_norm, y_norm, pen_down))
        return actions
