"""Dataset generation and loading for the drawing VLA."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset

from simulator.canvas import SimCanvas
from simulator.trajectory import Action, generate_square, generate_circle

# ---------------------------------------------------------------------------
# Action token vocabulary
#   0..127  → x bins
#   128..255 → y bins
#   256     → PEN_UP
#   257     → PEN_DOWN
#   258     → STOP
# ---------------------------------------------------------------------------
X_OFFSET = 0
Y_OFFSET = 128
PEN_UP_TOKEN = 256
PEN_DOWN_TOKEN = 257
STOP_TOKEN = 258
VOCAB_SIZE = 259


def action_to_tokens(action: Action) -> list[int]:
    """Convert an Action to a list of integer tokens.

    A normal action produces [x_token, y_token, pen_token].
    A stop action produces [STOP_TOKEN].
    """
    if action.stop:
        return [STOP_TOKEN]
    pen_token = PEN_DOWN_TOKEN if action.pen_down else PEN_UP_TOKEN
    return [X_OFFSET + action.x, Y_OFFSET + action.y, pen_token]


@dataclass
class Episode:
    """One complete drawing episode."""
    instruction: str
    canvas_frames: list[np.ndarray]  # (H, W, 3) uint8, one per step (includes t=0)
    action_tokens: list[int]         # flat token sequence ending with STOP_TOKEN


def generate_episode(
    shape: str,
    canvas_size: int = 128,
    rng: random.Random | None = None,
    num_segments: int = 32,
) -> Episode:
    """Generate a single training episode for the given shape.

    Runs the trajectory through SimCanvas so every canvas frame reflects
    the strokes drawn up to that step (closed-loop data).

    Args:
        shape: "square" or "circle"
        canvas_size: pixel dimension of the canvas
        rng: optional Random instance for reproducibility
        num_segments: segments used to approximate circles

    Returns:
        Episode with per-step canvas frames and flattened action tokens.
    """
    rng = rng or random.Random()

    if shape == "square":
        instruction, actions = generate_square(canvas_size=canvas_size, rng=rng)
    elif shape == "circle":
        instruction, actions = generate_circle(
            canvas_size=canvas_size, num_segments=num_segments, rng=rng
        )
    else:
        raise ValueError(f"Unknown shape: {shape!r}")

    canvas = SimCanvas(size=canvas_size)
    canvas_frames: list[np.ndarray] = [canvas.reset()]
    action_tokens: list[int] = []

    for action in actions:
        tokens = action_to_tokens(action)
        action_tokens.extend(tokens)
        if not action.stop:
            obs = canvas.step(action.x, action.y, action.pen_down)
            canvas_frames.append(obs)

    return Episode(
        instruction=instruction,
        canvas_frames=canvas_frames,
        action_tokens=action_tokens,
    )


class DrawingDataset(Dataset):
    """PyTorch dataset built from procedurally generated drawing episodes.

    Each item corresponds to one step in an episode: the canvas observation
    at that step and the full remaining action token sequence (for teacher-
    forced training with cross-entropy loss).

    Args:
        episodes: list of pre-generated Episode objects
        canvas_size: canvas height/width in pixels
    """

    def __init__(self, episodes: list[Episode], canvas_size: int = 128) -> None:
        self.episodes = episodes
        self.canvas_size = canvas_size
        # Flat index: (episode_idx, step_idx)
        self._index: list[tuple[int, int]] = [
            (ep_idx, step_idx)
            for ep_idx, ep in enumerate(episodes)
            for step_idx in range(len(ep.canvas_frames))
        ]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        """Return one training sample.

        Returns:
            dict with keys:
                canvas       – float tensor (3, H, W) in [0, 1]
                instruction  – str
                target_tokens – long tensor of all action tokens from this step onward
        """
        ep_idx, step_idx = self._index[idx]
        ep = self.episodes[ep_idx]

        canvas_np = ep.canvas_frames[step_idx].astype(np.float32) / 255.0
        canvas_tensor = torch.from_numpy(canvas_np).permute(2, 0, 1)  # (3, H, W)

        # 3 tokens per non-stop step; slice from current step's token offset
        token_offset = step_idx * 3
        target_tokens = torch.tensor(ep.action_tokens[token_offset:], dtype=torch.long)

        return {
            "canvas": canvas_tensor,
            "instruction": ep.instruction,
            "target_tokens": target_tokens,
        }


def generate_dataset(
    shapes: list[str],
    episodes_per_shape: int,
    canvas_size: int = 128,
    num_segments: int = 32,
    seed: int = 42,
) -> list[Episode]:
    """Generate a full dataset of episodes across all shapes.

    Args:
        shapes: shape names to generate, e.g. ["square", "circle"]
        episodes_per_shape: number of episodes per shape
        canvas_size: canvas size in pixels
        num_segments: circle approximation segments
        seed: base random seed for reproducibility

    Returns:
        Shuffled list of Episode objects.
    """
    rng = random.Random(seed)
    episodes: list[Episode] = []

    for shape in shapes:
        for _ in range(episodes_per_shape):
            ep = generate_episode(
                shape=shape,
                canvas_size=canvas_size,
                rng=rng,
                num_segments=num_segments,
            )
            episodes.append(ep)

    rng.shuffle(episodes)
    return episodes
