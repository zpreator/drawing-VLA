"""
Serial G-code bridge for controlling a 3D printer as a pen plotter.

The printer coordinate space is [0, bed_size_mm] x [0, bed_size_mm].
The model's discrete token space is [0, 127] for both x and y.
bin_to_mm() maps between them linearly.

Pen state is controlled via the Z axis:
  pen_down → Z = pen_down_z (pen touches paper)
  pen_up   → Z = pen_up_z   (pen clears paper)

Usage:
    with PrinterInterface("/dev/tty.usbmodem14201") as p:
        p.home()
        p.pen_up()
        p.move_to(10.0, 10.0)
        p.pen_down()
        p.move_to(50.0, 10.0)
        p.pen_up()
"""

from __future__ import annotations

import time
from typing import Optional

# pyserial is optional so the rest of the codebase can import without it
try:
    import serial
    _SERIAL_AVAILABLE = True
except ImportError:
    _SERIAL_AVAILABLE = False

# Number of discrete bins the model uses for each axis
_BINS = 128


def bin_to_mm(bin_val: int, bed_size_mm: float) -> float:
    """Map a model bin index [0, 127] to millimetres [0, bed_size_mm]."""
    return (bin_val / (_BINS - 1)) * bed_size_mm


class PrinterInterface:
    """
    Thin wrapper around a Marlin-style 3D printer's serial G-code interface.

    Args:
        port:         Serial port, e.g. "/dev/tty.usbmodem14201" or "COM3".
        baud:         Baud rate (default 115200, standard for Marlin).
        bed_size_mm:  Physical drawing area side length in mm (default 100).
        feed_rate:    XY travel speed in mm/min (default 3000).
        pen_down_z:   Z height where pen touches paper (default 0.0 mm).
        pen_up_z:     Z height for pen-lifted travel (default 5.0 mm).
        dry_run:      If True, print G-code to stdout instead of sending over serial.
        connect_timeout: Seconds to wait for printer "start" banner on connect.
    """

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        bed_size_mm: float = 100.0,
        feed_rate: int = 3000,
        pen_down_z: float = 0.0,
        pen_up_z: float = 5.0,
        dry_run: bool = False,
        connect_timeout: float = 5.0,
    ) -> None:
        self.port = port
        self.baud = baud
        self.bed_size_mm = bed_size_mm
        self.feed_rate = feed_rate
        self.pen_down_z = pen_down_z
        self.pen_up_z = pen_up_z
        self.dry_run = dry_run
        self.connect_timeout = connect_timeout

        self._serial: Optional["serial.Serial"] = None  # type: ignore[name-defined]
        self._pen_is_down = False

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "PrinterInterface":
        self.connect()
        return self

    def __exit__(self, *_) -> None:
        self.disconnect()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self.dry_run:
            print(f"[dry-run] Would connect to {self.port} @ {self.baud} baud")
            return
        if not _SERIAL_AVAILABLE:
            raise RuntimeError(
                "pyserial is not installed. Run: uv add pyserial"
            )
        self._serial = serial.Serial(self.port, self.baud, timeout=2)
        # Wait for Marlin's startup banner ("start\necho:...")
        deadline = time.time() + self.connect_timeout
        while time.time() < deadline:
            line = self._serial.readline().decode("ascii", errors="ignore").strip()
            if line:
                break
        # Flush any remaining startup noise
        time.sleep(0.5)
        self._serial.reset_input_buffer()

    def disconnect(self) -> None:
        if self._serial and self._serial.is_open:
            self._serial.close()
        self._serial = None

    # ------------------------------------------------------------------
    # Low-level G-code primitives
    # ------------------------------------------------------------------

    def send(self, gcode: str) -> None:
        """Send a single G-code line and wait for the "ok" acknowledgement."""
        line = gcode.strip() + "\n"
        if self.dry_run:
            print(f"[dry-run] {gcode.strip()}")
            return
        self._serial.write(line.encode("ascii"))
        self._wait_ok()

    def _wait_ok(self, timeout: float = 10.0) -> None:
        """Block until the printer replies with 'ok' (Marlin protocol)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            reply = self._serial.readline().decode("ascii", errors="ignore").strip()
            if reply.startswith("ok"):
                return
        raise TimeoutError("Printer did not acknowledge G-code within timeout")

    # ------------------------------------------------------------------
    # High-level motion commands
    # ------------------------------------------------------------------

    def home(self) -> None:
        """Home all axes (G28). Blocks until complete."""
        self.send("G28")
        # Switch to absolute positioning after homing
        self.send("G90")

    def set_units_mm(self) -> None:
        self.send("G21")  # metric units

    def pen_up(self) -> None:
        self.send(f"G1 Z{self.pen_up_z:.3f} F500")
        self._pen_is_down = False

    def pen_down(self) -> None:
        self.send(f"G1 Z{self.pen_down_z:.3f} F100")
        self._pen_is_down = True

    def move_to(self, x_mm: float, y_mm: float) -> None:
        """Move to (x_mm, y_mm) at the configured feed rate."""
        x_mm = max(0.0, min(x_mm, self.bed_size_mm))
        y_mm = max(0.0, min(y_mm, self.bed_size_mm))
        self.send(f"G1 X{x_mm:.3f} Y{y_mm:.3f} F{self.feed_rate}")

    # ------------------------------------------------------------------
    # Model-friendly interface
    # ------------------------------------------------------------------

    def execute_action(self, x_bin: int, y_bin: int, pen_down: bool) -> None:
        """
        Execute one model action step.

        Args:
            x_bin:    Model x token (0–127).
            y_bin:    Model y token (0–127).
            pen_down: True if pen should be in contact with paper.
        """
        x_mm = bin_to_mm(x_bin, self.bed_size_mm)
        y_mm = bin_to_mm(y_bin, self.bed_size_mm)

        # Change pen state before moving when lifting, after moving when lowering
        # (avoids dragging a raised pen and avoids a dot at the travel destination)
        if self._pen_is_down and not pen_down:
            self.pen_up()
        self.move_to(x_mm, y_mm)
        if not self._pen_is_down and pen_down:
            self.pen_down()
