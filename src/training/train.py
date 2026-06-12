"""Training loop for the DrawingVLA model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, random_split

from data.dataset import DrawingDataset, generate_dataset, STOP_TOKEN
from model.vla import DrawingVLA


@dataclass
class TrainingConfig:
    # Data
    shapes: list[str] = field(default_factory=lambda: ["square", "circle"])
    episodes_per_shape: int = 5000
    val_fraction: float = 0.1
    canvas_size: int = 128
    num_segments: int = 32
    seed: int = 42

    # Model
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    canvas_encoder_dim: int = 256
    policy_embed_dim: int = 256
    policy_num_layers: int = 4
    policy_num_heads: int = 8
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 50
    warmup_steps: int = 500
    grad_clip: float = 1.0
    checkpoint_dir: str = "checkpoints/"
    log_interval: int = 100
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def collate_fn(batch: list[dict]) -> dict:
    """Pad variable-length target_tokens to the batch maximum.

    Padding value is -100 so it is ignored by CrossEntropyLoss.
    """
    canvases = torch.stack([item["canvas"] for item in batch])
    instructions = [item["instruction"] for item in batch]
    tokens = pad_sequence(
        [item["target_tokens"] for item in batch],
        batch_first=True,
        padding_value=-100,
    )
    return {"canvas": canvases, "instruction": instructions, "target_tokens": tokens}


def train(config: TrainingConfig) -> None:
    """Main training entry point.

    Steps:
        1. Generate procedural dataset
        2. Split into train / val
        3. Instantiate model and optimizer
        4. Run teacher-forced training loop with cross-entropy loss
        5. Log metrics and save checkpoints

    Args:
        config: all hyperparameters
    """
    device = torch.device(config.device)
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # -- Data --
    print("Generating dataset...")
    episodes = generate_dataset(
        shapes=config.shapes,
        episodes_per_shape=config.episodes_per_shape,
        canvas_size=config.canvas_size,
        num_segments=config.num_segments,
        seed=config.seed,
    )
    dataset = DrawingDataset(episodes, canvas_size=config.canvas_size)
    val_size = int(len(dataset) * config.val_fraction)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )
    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn
    )

    # -- Model --
    model = DrawingVLA(
        clip_model=config.clip_model,
        clip_pretrained=config.clip_pretrained,
        canvas_encoder_dim=config.canvas_encoder_dim,
        policy_embed_dim=config.policy_embed_dim,
        policy_num_layers=config.policy_num_layers,
        policy_num_heads=config.policy_num_heads,
        dropout=config.dropout,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # TODO: add linear warmup + cosine decay scheduler
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    # -- Training loop --
    global_step = 0
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            canvas = batch["canvas"].to(device)              # (B, 3, H, W)
            instructions: list[str] = batch["instruction"]
            tokens = batch["target_tokens"].to(device)       # (B, T)  padded with -100

            # Teacher forcing: input is tokens[:, :-1], target is tokens[:, 1:]
            input_tokens = tokens[:, :-1].clone()
            input_tokens[input_tokens == -100] = 0           # replace padding with 0 for embedding lookup
            label_tokens = tokens[:, 1:]                     # still has -100 padding; ignored by loss

            logits = model(canvas, instructions, input_tokens)  # (B, T-1, vocab_size)
            loss = criterion(logits.reshape(-1, logits.size(-1)), label_tokens.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
            optimizer.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % config.log_interval == 0:
                print(f"[epoch {epoch + 1} | step {global_step}] loss={loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{config.epochs} | avg_loss={avg_loss:.4f}")

        # TODO: validation loop (token accuracy, stop-token F1)
        # TODO: save checkpoint to config.checkpoint_dir


if __name__ == "__main__":
    train(TrainingConfig())
