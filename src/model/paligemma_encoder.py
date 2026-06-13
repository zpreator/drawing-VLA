"""Frozen PaliGemma 2 encoder that maps (canvas image, instruction) → context vector."""
from __future__ import annotations

import torch
import torch.nn as nn
from PIL import Image


_HF_MODEL_ID = "google/paligemma2-3b-pt-224"
# PaliGemma 2 hidden size
_PALIGEMMA_DIM = 2048


class PaliGemmaEncoder(nn.Module):
    """Frozen PaliGemma 2 (3B) backbone + trainable linear projection.

    PaliGemma stays frozen throughout training — only `proj` is updated.
    Accepts a batch of PIL images and instruction strings, returns a
    fixed-size context vector per sample.

    Args:
        context_dim: output dimension of the projection (default 256).
        model_id:    HuggingFace model ID (override for testing/alternatives).
        dtype:       dtype for the frozen backbone weights (bfloat16 saves memory).
    """

    def __init__(
        self,
        context_dim: int = 256,
        model_id: str = _HF_MODEL_ID,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.dtype = dtype

        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.backbone = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtype,
        )
        self.backbone.requires_grad_(False)

        # Trainable projection: backbone hidden → context_dim (float32)
        self.proj = nn.Linear(_PALIGEMMA_DIM, context_dim)

    def forward(self, images: list[Image.Image], instructions: list[str]) -> torch.Tensor:
        """Encode a batch of (image, instruction) pairs.

        Args:
            images:       list of B PIL Images (canvas observations).
            instructions: list of B instruction strings.

        Returns:
            context: float32 tensor (B, context_dim)
        """
        device = self.proj.weight.device
        inputs = self.processor(
            images=images,
            text=instructions,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.backbone(
                **inputs,
                output_hidden_states=True,
            )

        # Mean-pool last hidden layer → (B, 2048) → project to context_dim
        hidden = outputs.hidden_states[-1].float()  # (B, seq, 2048)
        pooled = hidden.mean(dim=1)                  # (B, 2048)
        return self.proj(pooled)                     # (B, context_dim)
