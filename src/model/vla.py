"""Full VLA model: CLIP text encoder + canvas CNN encoder + transformer policy."""
from __future__ import annotations

import torch
import torch.nn as nn

from model.clip_encoder import CLIPTextEncoder
from model.image_encoder import CanvasCNNEncoder
from model.policy import ActionTransformerDecoder


class DrawingVLA(nn.Module):
    """Vision-Language-Action model for the pen-drawing task.

    Architecture summary:
        instruction → [CLIPTextEncoder (frozen)] → (B, 512)
        canvas      → [CanvasCNNEncoder]          → (B, 256)
                               ↓  cat + Linear
                          context (B, embed_dim)
                               ↓
                    [ActionTransformerDecoder]
                               ↓
                        logits (B, T, 259)

    Args:
        clip_model: CLIP model name for open_clip (e.g. "ViT-B-32")
        clip_pretrained: pretrained weight tag (e.g. "openai")
        canvas_encoder_dim: output dim of the canvas CNN encoder
        policy_embed_dim: transformer hidden dimension
        policy_num_layers: number of transformer decoder layers
        policy_num_heads: number of attention heads
        dropout: dropout probability
    """

    def __init__(
        self,
        clip_model: str = "ViT-B-32",
        clip_pretrained: str = "openai",
        canvas_encoder_dim: int = 256,
        policy_embed_dim: int = 256,
        policy_num_layers: int = 4,
        policy_num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.text_encoder = CLIPTextEncoder(clip_model, clip_pretrained)
        self.text_encoder.freeze()

        self.canvas_encoder = CanvasCNNEncoder(output_dim=canvas_encoder_dim)

        context_dim = self.text_encoder.output_dim + canvas_encoder_dim
        self.context_proj = nn.Linear(context_dim, policy_embed_dim)

        self.policy = ActionTransformerDecoder(
            embed_dim=policy_embed_dim,
            num_layers=policy_num_layers,
            num_heads=policy_num_heads,
            context_dim=policy_embed_dim,
            dropout=dropout,
        )

    def encode_context(
        self,
        canvas: torch.Tensor,
        instructions: list[str],
    ) -> torch.Tensor:
        """Encode canvas + instruction into a single context vector.

        Args:
            canvas: float tensor (B, 3, H, W)
            instructions: list of B instruction strings

        Returns:
            Context tensor (B, policy_embed_dim).
        """
        text_feat = self.text_encoder(instructions)                        # (B, 512)
        canvas_feat = self.canvas_encoder(canvas)                          # (B, 256)
        context = torch.cat([text_feat, canvas_feat], dim=-1)              # (B, 768)
        return self.context_proj(context)                                  # (B, embed_dim)

    def forward(
        self,
        canvas: torch.Tensor,
        instructions: list[str],
        token_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass for training.

        Args:
            canvas: float tensor (B, 3, H, W) — canvas at the current step
            instructions: list of B instruction strings
            token_seq: long tensor (B, T) — input token sequence (shifted right)

        Returns:
            Logits tensor (B, T, vocab_size).
        """
        context = self.encode_context(canvas, instructions)
        return self.policy(token_seq, context)

    @torch.inference_mode()
    def generate(
        self,
        canvas: torch.Tensor,
        instruction: str,
        max_steps: int = 100,
        temperature: float = 1.0,
    ) -> list[int]:
        """Closed-loop inference: generate action tokens for one canvas + instruction.

        Args:
            canvas: float tensor (1, 3, H, W) — current canvas observation
            instruction: instruction string
            max_steps: maximum number of (x, y, pen) steps before forcing stop
            temperature: sampling temperature

        Returns:
            List of integer action tokens ending with STOP_TOKEN.
        """
        context = self.encode_context(canvas, [instruction])
        return self.policy.generate(context, max_steps=max_steps, temperature=temperature)
