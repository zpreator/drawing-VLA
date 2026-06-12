"""Simulated 2D canvas for pen drawing."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


class SimCanvas:
    """128x128 raster canvas that accumulates pen strokes.

    When pen is down, a line segment is drawn from the previous robot position
    to the current (x, y) on each step. The updated canvas is fed back to the
    model as the next observation (closed-loop).

    Args:
        size: canvas width and height in pixels (default 128)
    """

    def __init__(self, size: int = 128) -> None:
        self.size = size
        self._canvas: np.ndarray = np.empty(0)
        self._prev_pos: tuple[int, int] | None = None
        self._pen_down: bool = False
        self.reset()

    def reset(self) -> np.ndarray:
        """Clear canvas to white. Returns initial (H, W, 3) uint8 observation."""
        self._canvas = np.full((self.size, self.size, 3), 255, dtype=np.uint8)
        self._prev_pos = None
        self._pen_down = False
        return self.get_observation()

    def step(self, x: int, y: int, pen_down: bool) -> np.ndarray:
        """Apply one action to the canvas.

        Args:
            x: target x bin in [0, size-1]
            y: target y bin in [0, size-1]
            pen_down: whether the pen is touching the canvas

        Returns:
            Updated canvas as (H, W, 3) uint8 numpy array.
        """
        if self._prev_pos is not None and pen_down:
            img = Image.fromarray(self._canvas)
            draw = ImageDraw.Draw(img)
            draw.line([self._prev_pos, (x, y)], fill=(0, 0, 0), width=1)
            self._canvas = np.array(img)

        self._prev_pos = (x, y)
        self._pen_down = pen_down
        return self.get_observation()

    def get_observation(self) -> np.ndarray:
        """Return a copy of the current canvas as (H, W, 3) uint8."""
        return self._canvas.copy()

    def to_pil(self) -> Image.Image:
        """Return current canvas as a PIL Image (for saving / display)."""
        return Image.fromarray(self._canvas)
