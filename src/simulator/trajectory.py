"""Parametric ground-truth trajectory generators for training shapes."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Action:
    """One robot action step."""
    x: int
    y: int
    pen_down: bool
    stop: bool = False


def generate_square(
    canvas_size: int = 128,
    min_side: int = 20,
    max_side: int = 80,
    rng: random.Random | None = None,
) -> tuple[str, list[Action]]:
    """Ground-truth action sequence for drawing an axis-aligned square.

    Randomizes side length and position within the canvas.

    Args:
        canvas_size: pixel dimensions of the square canvas
        min_side: minimum side length in pixels
        max_side: maximum side length in pixels
        rng: optional Random instance for reproducibility

    Returns:
        (instruction_text, actions)
    """
    rng = rng or random.Random()
    side = rng.randint(min_side, max_side)
    max_offset = canvas_size - side - 1
    x0 = rng.randint(0, max_offset)
    y0 = rng.randint(0, max_offset)
    x1, y1 = x0 + side, y0 + side

    # Trace: top-left → top-right → bottom-right → bottom-left → top-left (closed)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    actions: list[Action] = [Action(x=x0, y=y0, pen_down=False)]  # move to start
    for x, y in corners[1:]:
        actions.append(Action(x=x, y=y, pen_down=True))
    actions.append(Action(x=x0, y=y0, pen_down=False, stop=True))

    return "draw a square", actions


def generate_circle(
    canvas_size: int = 128,
    min_radius: int = 10,
    max_radius: int = 40,
    num_segments: int = 32,
    rng: random.Random | None = None,
) -> tuple[str, list[Action]]:
    """Ground-truth action sequence for drawing a circle.

    The circle is approximated by `num_segments` equal-length line segments.
    Randomizes radius and center position within the canvas.

    Args:
        canvas_size: pixel dimensions of the square canvas
        min_radius: minimum radius in pixels
        max_radius: maximum radius in pixels
        num_segments: number of line segments in the approximation
        rng: optional Random instance for reproducibility

    Returns:
        (instruction_text, actions)
    """
    rng = rng or random.Random()
    radius = rng.randint(min_radius, max_radius)
    margin = radius + 1
    cx = rng.randint(margin, canvas_size - margin - 1)
    cy = rng.randint(margin, canvas_size - margin - 1)

    angles = [2 * math.pi * i / num_segments for i in range(num_segments + 1)]
    points = [
        (int(cx + radius * math.cos(a)), int(cy + radius * math.sin(a)))
        for a in angles
    ]

    actions: list[Action] = [Action(x=points[0][0], y=points[0][1], pen_down=False)]
    for x, y in points[1:]:
        actions.append(Action(x=x, y=y, pen_down=True))
    actions.append(Action(x=points[0][0], y=points[0][1], pen_down=False, stop=True))

    return "draw a circle", actions
