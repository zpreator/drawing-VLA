"""
Standalone printer hardware test — no model required.

Sends a hard-coded square path as G-code actions to verify serial connectivity,
coordinate mapping, and pen up/down behaviour before the model is ready.

Usage:
    # Preview G-code without moving the printer:
    python scripts/test_printer.py --dry-run

    # Run on the real printer (adjust port as needed):
    python scripts/test_printer.py --port /dev/tty.usbmodem14201

    # Tune physical dimensions:
    python scripts/test_printer.py --port /dev/tty.usbmodem14201 --bed-size 80 --side 40

    # Watch the virtual canvas (the model's observation) render live, and
    # preview without the printer at the same time:
    python scripts/test_printer.py --dry-run --frame-delay 0.4
"""

import argparse
import sys
import os
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.hardware.printer import PrinterInterface, bin_to_mm  # noqa: E402
from src.simulator.canvas import SimCanvas  # noqa: E402


class VirtualCanvasView:
    """Mirror each physical action onto a SimCanvas — the model's-eye view.

    Every action sent to the printer is replayed through SimCanvas.step() with
    the exact same (x_bin, y_bin, pen_down), so what shows here is identical to
    the observation the model is trained on and would receive at inference time.

    Note on orientation: SimCanvas uses image coordinates (origin top-left, +y
    down), matching the training data. The printer bed's +y points "up", so the
    live view can look vertically mirrored relative to the physical drawing —
    that is expected; this view shows what the *model* sees, not the paper.

    Args:
        canvas_size: raster size in pixels (must match the model's 128 bins).
        live:        open a matplotlib window updated after each step.
        out_path:    where to save the final rendered canvas (PNG); None skips.
        save_frames: also dump one PNG per step into <out_path>/../frames/.
        frame_delay: seconds to pause per step so the animation is watchable.
    """

    def __init__(
        self,
        canvas_size: int = 128,
        live: bool = True,
        out_path: Path | None = None,
        save_frames: bool = False,
        frame_delay: float = 0.2,
    ) -> None:
        self.canvas = SimCanvas(size=canvas_size)
        self.canvas.reset()
        self.live = live
        self.out_path = out_path
        self.frame_delay = frame_delay
        self.step_idx = 0

        self._frames_dir: Path | None = None
        if save_frames and out_path is not None:
            self._frames_dir = out_path.parent / "frames"
            self._frames_dir.mkdir(parents=True, exist_ok=True)

        self._plt = None
        self._fig = None
        self._im = None
        if self.live:
            self._init_window()

    def _init_window(self) -> None:
        try:
            import matplotlib.pyplot as plt

            self._plt = plt
            plt.ion()
            self._fig, ax = plt.subplots(figsize=(4, 4))
            ax.set_title("Virtual canvas — model's view")
            ax.axis("off")
            self._im = ax.imshow(self.canvas.get_observation())
            self._fig.canvas.draw_idle()
            plt.pause(0.001)
        except Exception as exc:  # headless / no GUI backend
            print(f"[virtual] live window unavailable ({exc}); saving frames instead")
            self.live = False
            if self._frames_dir is None and self.out_path is not None:
                self._frames_dir = self.out_path.parent / "frames"
                self._frames_dir.mkdir(parents=True, exist_ok=True)

    def update(self, x_bin: int, y_bin: int, pen_down: bool) -> None:
        """Apply one action to the virtual canvas and refresh the view."""
        self.canvas.step(x_bin, y_bin, pen_down)
        self.step_idx += 1

        if self.live and self._im is not None:
            self._im.set_data(self.canvas.get_observation())
            self._fig.canvas.draw_idle()
            self._plt.pause(self.frame_delay)

        if self._frames_dir is not None:
            self.canvas.to_pil().save(self._frames_dir / f"frame_{self.step_idx:03d}.png")

    def finish(self) -> None:
        """Save the final canvas and hold the window open until dismissed."""
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self.canvas.to_pil().save(self.out_path)
            print(f"[virtual] final canvas saved -> {self.out_path}")
        if self._frames_dir is not None:
            print(f"[virtual] {self.step_idx} frames saved -> {self._frames_dir}")
        if self.live and self._plt is not None:
            print("[virtual] close the canvas window to exit.")
            self._plt.ioff()
            self._plt.show()


def square_bins(side_bins: int = 64, origin_bins: int = 32) -> list[tuple[int, int, bool]]:
    """
    Return a list of (x_bin, y_bin, pen_down) tuples tracing a square.

    Args:
        side_bins:    Side length in bins (default 64 → half the 128-bin canvas).
        origin_bins:  Bottom-left corner in bins (default 32 → centred on canvas).

    Returns:
        List of (x_bin, y_bin, pen_down) tuples.
    """
    o = origin_bins
    s = side_bins
    corners = [
        (o,     o),      # bottom-left
        (o + s, o),      # bottom-right
        (o + s, o + s),  # top-right
        (o,     o + s),  # top-left
        (o,     o),      # back to start (closes the square)
    ]
    actions = []
    for i, (x, y) in enumerate(corners):
        actions.append((x, y, i > 0))  # pen up on first move, down thereafter
    return actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Test printer hardware connection")
    parser.add_argument("--port", default="/dev/tty.usbmodem14201", help="Serial port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--bed-size", type=float, default=100.0, metavar="MM",
                        help="Physical drawing area in mm (default 100)")
    parser.add_argument("--feed", type=int, default=3000, metavar="MM_MIN",
                        help="XY travel speed in mm/min (default 3000)")
    parser.add_argument("--pen-down-z", type=float, default=0.0, metavar="MM")
    parser.add_argument("--pen-up-z", type=float, default=5.0, metavar="MM")
    parser.add_argument("--side", type=int, default=64, metavar="BINS",
                        help="Square side length in bins 0-127 (default 64)")
    parser.add_argument("--origin", type=int, default=32, metavar="BINS",
                        help="Square bottom-left corner in bins (default 32)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print G-code to stdout without connecting to printer")
    # Virtual-canvas mirror (the observation the model is trained on)
    parser.add_argument("--no-live", action="store_true",
                        help="Disable the live virtual-canvas window")
    parser.add_argument("--virtual-out", default="scripts/_virtual/virtual_canvas.png",
                        metavar="PATH",
                        help="Where to save the final virtual canvas PNG "
                             "(default scripts/_virtual/virtual_canvas.png)")
    parser.add_argument("--save-frames", action="store_true",
                        help="Save one virtual-canvas PNG per step alongside --virtual-out")
    parser.add_argument("--frame-delay", type=float, default=0.2, metavar="SEC",
                        help="Pause per step for the live view (default 0.2s)")
    args = parser.parse_args()

    actions = square_bins(side_bins=args.side, origin_bins=args.origin)

    # Print what the path looks like in mm before starting
    print("Square path (mm):")
    for x_bin, y_bin, pen_down in actions:
        x_mm = bin_to_mm(x_bin, args.bed_size)
        y_mm = bin_to_mm(y_bin, args.bed_size)
        state = "pen_down" if pen_down else "pen_up "
        print(f"  [{state}]  X={x_mm:6.2f}  Y={y_mm:6.2f}  (bins {x_bin},{y_bin})")
    print()

    # Virtual canvas mirrors every action the printer receives — this is the
    # exact observation the model is trained on / would see at inference.
    virtual = VirtualCanvasView(
        canvas_size=128,
        live=not args.no_live,
        out_path=Path(args.virtual_out) if args.virtual_out else None,
        save_frames=args.save_frames,
        frame_delay=args.frame_delay,
    )

    with PrinterInterface(
        port=args.port,
        baud=args.baud,
        bed_size_mm=args.bed_size,
        feed_rate=args.feed,
        pen_down_z=args.pen_down_z,
        pen_up_z=args.pen_up_z,
        dry_run=args.dry_run,
    ) as printer:
        printer.set_units_mm()
        printer.home()
        printer.pen_up()

        print("Executing square path...")
        for x_bin, y_bin, pen_down in actions:
            printer.execute_action(x_bin, y_bin, pen_down)
            virtual.update(x_bin, y_bin, pen_down)  # mirror onto the model's view

        printer.pen_up()
        print("Done. Pen raised.")

    virtual.finish()


if __name__ == "__main__":
    main()
