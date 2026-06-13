"""Dataset generation and loading for the π0-style drawing VLA.

Each training item is a (partial_canvas, instruction, full_remaining_trajectory) tuple.
Trajectories are continuous float32 tensors — no token vocabulary.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from simulator.canvas import SimCanvas
from simulator.trajectory import Action, generate_square, generate_circle


@dataclass
class Episode:
    """One complete drawing episode."""
    instruction: str
    canvas_frames: list[np.ndarray]  # (H, W, 3) uint8, one per step (includes t=0)
    actions: list[Action]            # ground-truth actions (excluding stop)


def generate_episode(
    shape: str,
    canvas_size: int = 128,
    rng: random.Random | None = None,
    num_segments: int = 32,
) -> Episode:
    """Generate a single training episode for the given shape.

    Runs the trajectory through SimCanvas so every canvas frame reflects
    the strokes drawn up to that step.

    Args:
        shape:       "square" or "circle"
        canvas_size: pixel dimension of the canvas
        rng:         optional Random instance for reproducibility
        num_segments: segments used to approximate circles

    Returns:
        Episode with per-step canvas frames and ground-truth Action list.
    """
    rng = rng or random.Random()

    if shape == "square":
        instruction, all_actions = generate_square(canvas_size=canvas_size, rng=rng)
    elif shape == "circle":
        instruction, all_actions = generate_circle(
            canvas_size=canvas_size, num_segments=num_segments, rng=rng
        )
    else:
        raise ValueError(f"Unknown shape: {shape!r}")

    # Filter out the stop action — it carries no spatial information
    actions = [a for a in all_actions if not a.stop]

    canvas = SimCanvas(size=canvas_size)
    canvas_frames: list[np.ndarray] = [canvas.reset()]

    for action in actions:
        obs = canvas.step(action.x, action.y, action.pen_down)
        canvas_frames.append(obs)

    return Episode(
        instruction=instruction,
        canvas_frames=canvas_frames,
        actions=actions,
    )


def actions_to_trajectory(
    actions: list[Action], canvas_size: int = 128
) -> np.ndarray:
    """Convert a list of Actions to a continuous trajectory array.

    Args:
        actions:     list of Action objects
        canvas_size: canvas dimension (used to normalise coordinates to [0,1])

    Returns:
        (N, 3) float32 array — each row is (x_norm, y_norm, pen_down)
    """
    rows = []
    for a in actions:
        rows.append([a.x / (canvas_size - 1), a.y / (canvas_size - 1), float(a.pen_down)])
    return np.array(rows, dtype=np.float32)


class DrawingDataset(Dataset):
    """PyTorch dataset of partial-canvas → remaining-trajectory pairs.

    Each item is one episode with a randomly chosen split point.  The canvas
    observation up to the split is the model input; the trajectory from the
    split onward is the supervision target (padded to T_max steps).

    Args:
        episodes:      list of pre-generated Episode objects
        canvas_size:   canvas height/width in pixels
        t_max:         maximum trajectory length; shorter trajectories are padded
        split_min_frac: earliest allowed split as a fraction of episode length
        split_max_frac: latest allowed split as a fraction of episode length
    """

    def __init__(
        self,
        episodes: list[Episode],
        canvas_size: int = 128,
        t_max: int = 100,
        split_min_frac: float = 0.2,
        split_max_frac: float = 0.8,
    ) -> None:
        self.episodes = episodes
        self.canvas_size = canvas_size
        self.t_max = t_max
        self.split_min_frac = split_min_frac
        self.split_max_frac = split_max_frac

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict:
        """Return one training sample with a random split point.

        Returns:
            dict with keys:
                canvas      – float32 tensor (3, H, W) in [0, 1]
                instruction – str
                trajectory  – float32 tensor (T_max, 3), padded with zeros
                mask        – bool tensor (T_max,) — True for real steps
        """
        ep = self.episodes[idx]
        n = len(ep.actions)

        lo = max(0, int(n * self.split_min_frac))
        hi = max(lo + 1, int(n * self.split_max_frac))
        split = random.randint(lo, hi)

        canvas_np = ep.canvas_frames[split].astype(np.float32) / 255.0
        canvas_tensor = torch.from_numpy(canvas_np).permute(2, 0, 1)  # (3, H, W)

        remaining = ep.actions[split:]
        traj_np = actions_to_trajectory(remaining, canvas_size=self.canvas_size)
        real_len = min(len(traj_np), self.t_max)

        trajectory = torch.zeros(self.t_max, 3, dtype=torch.float32)
        trajectory[:real_len] = torch.from_numpy(traj_np[:real_len])

        mask = torch.zeros(self.t_max, dtype=torch.bool)
        mask[:real_len] = True

        return {
            "canvas": canvas_tensor,
            "instruction": ep.instruction,
            "trajectory": trajectory,
            "mask": mask,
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
        shapes:             shape names, e.g. ["square", "circle"]
        episodes_per_shape: number of episodes per shape
        canvas_size:        canvas size in pixels
        num_segments:       circle approximation segments
        seed:               base random seed for reproducibility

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


def collate_fn(batch: list[dict]) -> dict:
    """Collate a list of dataset items into a batch.

    canvas and trajectory/mask are stacked; instructions remain a list.
    """
    return {
        "canvas": torch.stack([b["canvas"] for b in batch]),
        "instruction": [b["instruction"] for b in batch],
        "trajectory": torch.stack([b["trajectory"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
    }
