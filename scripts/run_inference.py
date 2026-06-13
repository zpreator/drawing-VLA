"""
π0-style inference: camera snapshot → model → printer completes the drawing.

Usage:
    # Dry-run (no printer, no camera — uses a blank white canvas):
    python scripts/run_inference.py --checkpoint checkpoints/best.pt \
        --instruction "complete the square" --dry-run

    # Real printer, camera snapshot:
    python scripts/run_inference.py --checkpoint checkpoints/best.pt \
        --instruction "complete the square" --port /dev/tty.usbmodem14201

    # Save the model's view of the canvas:
    python scripts/run_inference.py --checkpoint checkpoints/best.pt \
        --instruction "complete the square" --dry-run --save-canvas out.png
"""

import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
from PIL import Image

from src.hardware.printer import PrinterInterface


def capture_camera(size: int = 128) -> Image.Image:
    """Grab one frame from the default camera, crop to square, resize to size×size."""
    try:
        import cv2
    except ImportError:
        raise RuntimeError("opencv-python is required for camera capture: uv add opencv-python")

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to capture camera frame")

    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    cropped = frame[y0:y0+side, x0:x0+side]
    resized = cv2.resize(cropped, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def load_model(checkpoint_path: str, device: torch.device):
    """Load PiZeroVLA and restore trained weights from checkpoint."""
    from src.model.pi_zero_vla import PiZeroVLA
    from src.training.train import TrainingConfig

    ckpt = torch.load(checkpoint_path, map_location=device)
    config: TrainingConfig = ckpt["config"]

    model = PiZeroVLA(
        context_dim=config.context_dim,
        t_max=config.t_max,
        hidden_dim=config.hidden_dim,
        noise_steps=config.noise_steps,
        ddim_steps=config.ddim_steps,
        paligemma_id=config.paligemma_id,
    ).to(device)

    model.head.load_state_dict(ckpt["head_state"])
    model.encoder.proj.load_state_dict(ckpt["proj_state"])
    model.eval()
    return model, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run π0 inference and draw with printer")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--instruction", default="complete the square",
                        help="Natural language instruction")
    parser.add_argument("--port", default="/dev/tty.usbmodem14201",
                        help="Printer serial port")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--bed-size", type=float, default=100.0, metavar="MM")
    parser.add_argument("--feed", type=int, default=3000, metavar="MM_MIN")
    parser.add_argument("--pen-down-z", type=float, default=0.0)
    parser.add_argument("--pen-up-z", type=float, default=5.0)
    parser.add_argument("--ddim-steps", type=int, default=20,
                        help="DDIM denoising steps (fewer = faster, less accurate)")
    parser.add_argument("--camera", action="store_true",
                        help="Capture canvas via webcam instead of using blank image")
    parser.add_argument("--canvas-image", metavar="PATH",
                        help="Load canvas from image file instead of camera/blank")
    parser.add_argument("--save-canvas", metavar="PATH",
                        help="Save the input canvas image used for inference")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print G-code to stdout without connecting to printer")
    parser.add_argument("--device", default=None,
                        help="torch device (default: cuda > mps > cpu)")
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Canvas observation
    if args.canvas_image:
        canvas_img = Image.open(args.canvas_image).convert("RGB").resize((128, 128))
        print(f"Canvas loaded from {args.canvas_image}")
    elif args.camera:
        print("Capturing camera frame...")
        canvas_img = capture_camera(size=128)
        print("Camera frame captured.")
    else:
        canvas_img = Image.fromarray(np.full((128, 128, 3), 255, dtype=np.uint8))
        print("Using blank white canvas (no camera / no image provided).")

    if args.save_canvas:
        canvas_img.save(args.save_canvas)
        print(f"Canvas saved → {args.save_canvas}")

    # Model
    print(f"Loading model from {args.checkpoint}...")
    model, config = load_model(args.checkpoint, device)

    # Inference — one forward pass, full trajectory
    print(f"Running inference: '{args.instruction}'")
    actions = model.generate(
        image=canvas_img,
        instruction=args.instruction,
        ddim_steps=args.ddim_steps,
    )
    print(f"Generated {len(actions)} action steps.")

    # Execute on printer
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

        for x_norm, y_norm, pen_down in actions:
            # Convert normalized [0,1] coords directly to mm
            x_mm = x_norm * args.bed_size
            y_mm = y_norm * args.bed_size
            if printer._pen_is_down and not pen_down:
                printer.pen_up()
            printer.move_to(x_mm, y_mm)
            if not printer._pen_is_down and pen_down:
                printer.pen_down()

        printer.pen_up()
        print("Done.")


if __name__ == "__main__":
    main()
