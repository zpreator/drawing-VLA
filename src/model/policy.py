"""Autoregressive transformer policy head for action token generation."""
from __future__ import annotations

import torch
import torch.nn as nn

from data.dataset import VOCAB_SIZE, STOP_TOKEN


class ActionTransformerDecoder(nn.Module):
    """Transformer decoder that autoregressively predicts action tokens.

    Conditions on a context vector (combined text + canvas embedding) as
    cross-attention memory. During training, generates all tokens in parallel
    with teacher forcing and a causal mask. During inference, generates one
    token at a time until STOP is emitted or max_steps is reached.

    Token sequence structure:
        [x₀, y₀, pen₀,  x₁, y₁, pen₁,  …,  STOP]

    Args:
        vocab_size: total action token vocabulary size (default 259)
        embed_dim: token embedding and transformer hidden dimension
        num_layers: number of TransformerDecoderLayer blocks
        num_heads: number of self- and cross-attention heads
        context_dim: dimensionality of the incoming context vector
        max_seq_len: maximum supported sequence length
        dropout: dropout probability applied in transformer layers
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        context_dim: int = 256,
        max_seq_len: int = 300,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        self.context_proj = nn.Linear(context_dim, embed_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(embed_dim, vocab_size)

    def forward(
        self,
        token_seq: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass.

        Args:
            token_seq: long tensor (B, T) — input token sequence (shifted right)
            context: float tensor (B, context_dim) — combined text + canvas embedding

        Returns:
            Logits tensor (B, T, vocab_size).
        """
        B, T = token_seq.shape
        positions = torch.arange(T, device=token_seq.device).unsqueeze(0)  # (1, T)
        x = self.token_embed(token_seq) + self.pos_embed(positions)         # (B, T, D)

        memory = self.context_proj(context).unsqueeze(1)                    # (B, 1, D)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        out = self.transformer(x, memory, tgt_mask=causal_mask)             # (B, T, D)
        return self.output_head(out)                                         # (B, T, vocab_size)

    @torch.inference_mode()
    def generate(
        self,
        context: torch.Tensor,
        max_steps: int = 100,
        temperature: float = 1.0,
    ) -> list[int]:
        """Autoregressively generate an action token sequence.

        Samples one token at a time until STOP_TOKEN is emitted or
        max_steps * 3 tokens have been generated.

        Args:
            context: float tensor (1, context_dim) — single-sample context
            max_steps: maximum number of (x, y, pen) steps before forcing stop
            temperature: softmax temperature; lower = more greedy

        Returns:
            List of integer tokens ending with STOP_TOKEN.
        """
        # TODO: implement autoregressive sampling loop
        # Pseudocode:
        #   generated = []
        #   for _ in range(max_steps * 3 + 1):
        #       logits = forward(tensor(generated).unsqueeze(0), context)
        #       next_token = sample(logits[0, -1] / temperature)
        #       generated.append(next_token)
        #       if next_token == STOP_TOKEN: break
        #   return generated
        raise NotImplementedError("Autoregressive generate() not yet implemented")
