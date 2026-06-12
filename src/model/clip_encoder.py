"""Frozen CLIP text encoder wrapper."""
from __future__ import annotations

import torch
import torch.nn as nn


class CLIPTextEncoder(nn.Module):
    """Wraps a frozen CLIP text encoder to produce instruction embeddings.

    Uses open_clip (open-clip-torch) to load pretrained CLIP weights.
    The encoder is kept frozen during V1 training — only the canvas encoder
    and policy head are updated.

    Args:
        model_name: CLIP model identifier, e.g. "ViT-B-32"
        pretrained: pretrained weight tag, e.g. "openai"
    """

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai") -> None:
        super().__init__()
        import open_clip  # deferred so import errors are obvious at construction time
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self._model = model
        self._tokenizer = open_clip.get_tokenizer(model_name)
        # ViT-B/32 text output is 512-dim; adjust if using a different model
        self.output_dim: int = model.text_projection.shape[1] if hasattr(model, "text_projection") else 512

    def forward(self, texts: list[str]) -> torch.Tensor:
        """Encode a batch of text instructions.

        Args:
            texts: list of B instruction strings

        Returns:
            L2-normalized text embeddings of shape (B, output_dim).
        """
        device = next(self.parameters()).device
        tokens = self._tokenizer(texts).to(device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
        return features / features.norm(dim=-1, keepdim=True)

    def freeze(self) -> None:
        """Freeze all parameters. Call once after construction."""
        for param in self.parameters():
            param.requires_grad = False
