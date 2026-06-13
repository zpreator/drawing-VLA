"""Small MLP denoising network for the diffusion action head."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard sinusoidal embedding for diffusion timesteps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) integer timesteps

        Returns:
            (B, dim) float32 embeddings
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)    # (B, dim)
        return self.proj(emb)


class DiffusionActionHead(nn.Module):
    """MLP denoising network for trajectory diffusion.

    Takes a noisy trajectory + diffusion timestep + context vector and
    predicts the clean (denoised) trajectory.

    Architecture:
        [flat_noisy_traj | t_emb | context] → 4-layer MLP → flat_clean_traj

    Args:
        t_max:       maximum trajectory length in steps (default 100).
        action_dim:  values per step — x_norm, y_norm, pen (default 3).
        context_dim: size of context vector from PaliGemmaEncoder (default 256).
        hidden_dim:  MLP hidden width (default 512).
        t_emb_dim:   timestep embedding dimension (default 256).
        noise_steps: total diffusion timesteps T (default 100).
    """

    def __init__(
        self,
        t_max: int = 100,
        action_dim: int = 3,
        context_dim: int = 256,
        hidden_dim: int = 512,
        t_emb_dim: int = 256,
        noise_steps: int = 100,
    ) -> None:
        super().__init__()
        self.t_max = t_max
        self.action_dim = action_dim
        self.noise_steps = noise_steps

        self.t_emb = SinusoidalTimestepEmbedding(t_emb_dim)

        traj_flat = t_max * action_dim
        in_dim = traj_flat + t_emb_dim + context_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, traj_flat),
        )

        # Cosine noise schedule (pre-computed, not trainable)
        self.register_buffer("alphas_cumprod", self._cosine_alphas(noise_steps))

    @staticmethod
    def _cosine_alphas(T: int) -> torch.Tensor:
        """Cosine schedule for alpha_bar (cumulative product of 1-beta)."""
        steps = torch.arange(T + 1, dtype=torch.float32)
        f = torch.cos((steps / T + 0.008) / 1.008 * math.pi / 2) ** 2
        alphas = f / f[0]
        return alphas[1:]   # (T,) — alphas_cumprod[t] = ᾱ_t

    def add_noise(
        self, trajectory: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion: add noise at timestep t.

        Args:
            trajectory: (B, T_max, 3) clean trajectory
            t:          (B,) integer timesteps in [0, noise_steps)

        Returns:
            (noisy_trajectory, noise) both (B, T_max, 3)
        """
        alphas = self.alphas_cumprod[t].view(-1, 1, 1)   # (B, 1, 1)
        noise = torch.randn_like(trajectory)
        noisy = alphas.sqrt() * trajectory + (1 - alphas).sqrt() * noise
        return noisy, noise

    def forward(
        self,
        noisy_trajectory: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """Predict clean trajectory from noisy input.

        Args:
            noisy_trajectory: (B, T_max, 3)
            t:                (B,) integer timesteps
            context:          (B, context_dim)

        Returns:
            pred_trajectory: (B, T_max, 3)
        """
        B = noisy_trajectory.shape[0]
        flat = noisy_trajectory.reshape(B, -1)           # (B, T_max*3)
        t_emb = self.t_emb(t)                            # (B, t_emb_dim)
        x = torch.cat([flat, t_emb, context], dim=-1)    # (B, in_dim)
        out = self.mlp(x)                                # (B, T_max*3)
        return out.reshape(B, self.t_max, self.action_dim)

    @torch.no_grad()
    def ddim_sample(
        self,
        context: torch.Tensor,
        ddim_steps: int = 20,
    ) -> torch.Tensor:
        """DDIM inference: denoise from pure Gaussian noise.

        Args:
            context:     (B, context_dim)
            ddim_steps:  number of denoising steps (default 20)

        Returns:
            trajectory: (B, T_max, 3) predicted clean trajectory
        """
        B = context.shape[0]
        device = context.device
        traj = torch.randn(B, self.t_max, self.action_dim, device=device)

        # Evenly spaced timestep sequence descending from T-1 to 0
        timesteps = torch.linspace(
            self.noise_steps - 1, 0, ddim_steps, device=device
        ).long()

        for i, t_val in enumerate(timesteps):
            t = t_val.expand(B)
            pred_x0 = self.forward(traj, t, context)

            alpha_t = self.alphas_cumprod[t_val]
            if i < ddim_steps - 1:
                alpha_prev = self.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_prev = torch.tensor(1.0, device=device)

            # DDIM deterministic update
            traj = (
                alpha_prev.sqrt() * pred_x0
                + (1 - alpha_prev).sqrt()
                * (traj - alpha_t.sqrt() * pred_x0)
                / (1 - alpha_t).sqrt().clamp(min=1e-8)
            )

        return traj
