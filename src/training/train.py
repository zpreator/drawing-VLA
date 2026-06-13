"""Training loop for the π0-style drawing VLA."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, random_split
from PIL import Image
import numpy as np

from data.dataset import DrawingDataset, generate_dataset, collate_fn
from model.pi_zero_vla import PiZeroVLA


@dataclass
class TrainingConfig:
    # Data
    shapes: list[str] = field(default_factory=lambda: ["square", "circle"])
    episodes_per_shape: int = 5000
    val_fraction: float = 0.1
    canvas_size: int = 128
    num_segments: int = 32
    seed: int = 42
    t_max: int = 100            # max trajectory steps (padding target)
    split_min_frac: float = 0.2
    split_max_frac: float = 0.8

    # Model
    context_dim: int = 256
    hidden_dim: int = 512
    noise_steps: int = 100
    ddim_steps: int = 20
    paligemma_id: str = "google/paligemma2-3b-pt-224"

    # Training
    batch_size: int = 16        # smaller than before — PaliGemma is larger
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 50
    warmup_steps: int = 500
    grad_clip: float = 1.0
    checkpoint_dir: str = "checkpoints/"
    log_interval: int = 100
    device: str = field(
        default_factory=lambda: (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> LambdaLR:
    """Linear warmup then cosine decay."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda)


def canvas_tensor_to_pil(canvas: torch.Tensor) -> Image.Image:
    """Convert a (3, H, W) float32 [0,1] tensor to a PIL Image."""
    arr = (canvas.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def evaluate(model: PiZeroVLA, loader: DataLoader, device: torch.device) -> float:
    """Validation pass — returns average MSE loss."""
    model.eval()
    total_loss = 0.0
    for batch in loader:
        images = [canvas_tensor_to_pil(c) for c in batch["canvas"]]
        instructions: list[str] = batch["instruction"]
        trajectory = batch["trajectory"].to(device)
        mask = batch["mask"].to(device)
        loss = model(images, instructions, trajectory, mask)
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def train(config: TrainingConfig) -> None:
    """Main training entry point.

    1. Generate procedural dataset
    2. Split into train / val
    3. Instantiate PiZeroVLA (PaliGemma frozen, diffusion head trainable)
    4. Diffusion MSE training loop
    5. Log metrics and save checkpoints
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
    dataset = DrawingDataset(
        episodes,
        canvas_size=config.canvas_size,
        t_max=config.t_max,
        split_min_frac=config.split_min_frac,
        split_max_frac=config.split_max_frac,
    )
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
    print(f"Loading PiZeroVLA (device={config.device})...")
    model = PiZeroVLA(
        context_dim=config.context_dim,
        t_max=config.t_max,
        hidden_dim=config.hidden_dim,
        noise_steps=config.noise_steps,
        ddim_steps=config.ddim_steps,
        paligemma_id=config.paligemma_id,
    ).to(device)

    # Only train the diffusion head + context projection
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {n_trainable:,} / {n_total:,} params")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps = config.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, config.warmup_steps, total_steps)
    checkpoint_dir = Path(config.checkpoint_dir)
    best_val_loss = float("inf")

    # -- Training loop --
    global_step = 0
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            images = [canvas_tensor_to_pil(c) for c in batch["canvas"]]
            instructions: list[str] = batch["instruction"]
            trajectory = batch["trajectory"].to(device)   # (B, T_max, 3)
            mask = batch["mask"].to(device)                # (B, T_max)

            loss = model(images, instructions, trajectory, mask)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % config.log_interval == 0:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"[epoch {epoch + 1} | step {global_step}] "
                    f"loss={loss.item():.4f} lr={lr:.2e}"
                )

        avg_loss = epoch_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"train_loss={avg_loss:.4f} | val_loss={val_loss:.4f}"
        )

        # -- Checkpoint (save only trainable weights + projection) --
        ckpt = {
            "epoch": epoch + 1,
            "global_step": global_step,
            # Only save the small trainable parts, not the 3B frozen backbone
            "head_state": model.head.state_dict(),
            "proj_state": model.encoder.proj.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": config,
            "val_loss": val_loss,
        }
        torch.save(ckpt, checkpoint_dir / "last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, checkpoint_dir / "best.pt")
            print(f"  ↳ new best (val_loss={val_loss:.4f}), saved best.pt")


if __name__ == "__main__":
    train(TrainingConfig())
