"""Closed-loop rollout evaluation: render what the model actually draws.

Token accuracy only measures next-token agreement under teacher forcing. This
module instead lets the model generate a full action sequence, replays it
through the SimCanvas, and saves the rendered drawings so drawing quality can
be inspected (and crudely scored) as training progresses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data.dataset import decode_action_tokens, DecodeStats
from model.vla import DrawingVLA
from simulator.canvas import SimCanvas


def render_rollout(
    model: DrawingVLA,
    instruction: str,
    *,
    canvas_size: int = 128,
    device: torch.device | None = None,
    max_steps: int = 100,
    temperature: float = 0.0,
) -> tuple[Image.Image, DecodeStats]:
    """Generate one drawing for `instruction` and replay it on a fresh canvas.

    Generation is one-shot from the blank canvas (matching the step-0 training
    distribution, where the model predicts the entire remaining sequence).

    Returns:
        (rendered_canvas_image, decode_stats)
    """
    if device is None:
        device = next(model.parameters()).device

    canvas = SimCanvas(size=canvas_size)
    obs = canvas.reset()  # (H, W, 3) uint8
    obs_tensor = (
        torch.from_numpy(obs.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )

    was_training = model.training
    model.eval()
    tokens = model.generate(
        obs_tensor, instruction, max_steps=max_steps, temperature=temperature
    )
    if was_training:
        model.train()

    actions, stats = decode_action_tokens(tokens, canvas_size=canvas_size)
    for a in actions:
        canvas.step(a.x, a.y, a.pen_down)

    return canvas.to_pil(), stats


def rollout_grid(
    model: DrawingVLA,
    instructions: list[str],
    *,
    samples_per_instruction: int = 4,
    canvas_size: int = 128,
    device: torch.device | None = None,
    max_steps: int = 100,
    temperature: float = 0.7,
    save_path: str | Path | None = None,
    label: str | None = None,
) -> dict:
    """Render a grid of rollouts (rows = instructions, cols = samples).

    Saves a labeled PNG (if `save_path` given) and returns aggregate parse
    metrics so training can log how often the model emits well-formed,
    properly-terminated sequences.

    Args:
        instructions: one prompt per grid row.
        samples_per_instruction: rollouts per prompt (sampled, so >1 shows variety).
        temperature: sampling temperature for the grid (0 = deterministic).
        save_path: where to write the PNG; skipped if None.
        label: caption drawn at the top of the grid (e.g. "epoch 5").

    Returns:
        dict with stop_rate, valid_triple_rate, mean_valid_triples, n_rollouts.
    """
    rows, cols = len(instructions), samples_per_instruction
    pad, header = 4, (18 if label else 0)
    cell = canvas_size + pad
    grid = Image.new(
        "RGB", (cols * cell + pad, rows * cell + pad + header), color=(180, 180, 180)
    )

    total = rows * cols
    n_stopped = 0
    n_valid_triples = 0
    n_total_triples = 0  # valid + malformed-equivalent, for a validity ratio

    for r, instruction in enumerate(instructions):
        for c in range(cols):
            img, stats = render_rollout(
                model,
                instruction,
                canvas_size=canvas_size,
                device=device,
                max_steps=max_steps,
                temperature=temperature,
            )
            x = pad + c * cell
            y = pad + header + r * cell
            grid.paste(img, (x, y))

            n_stopped += int(stats.stopped)
            n_valid_triples += stats.valid_triples
            n_total_triples += stats.valid_triples + stats.malformed_tokens

    if label:
        ImageDraw.Draw(grid).text((pad, 4), label, fill=(0, 0, 0))

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(save_path)

    return {
        "n_rollouts": total,
        "stop_rate": n_stopped / max(1, total),
        "valid_triple_rate": n_valid_triples / max(1, n_total_triples),
        "mean_valid_triples": n_valid_triples / max(1, total),
    }
