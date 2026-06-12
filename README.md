# drawing-VLA

A custom Vision-Language-Action (VLA) model that controls a "3D printer with a pen" to draw shapes from natural-language instructions.

**"draw a square"** → robot draws a square.  
**"draw a circle"** → robot draws a circle.

See **[docs/DESIGN.md](docs/DESIGN.md)** for the full design doc covering the action space, model architecture, training approach, evaluation plan, and stretch goals.

## Project structure

```
drawing-VLA/
├── configs/
│   └── default.yaml          # all hyperparameters in one place
├── docs/
│   └── DESIGN.md             # design document
├── src/
│   ├── simulator/
│   │   ├── canvas.py         # SimCanvas: 128×128 raster renderer
│   │   └── trajectory.py     # parametric trajectory generators (square, circle)
│   ├── data/
│   │   └── dataset.py        # episode generation + PyTorch Dataset
│   ├── model/
│   │   ├── clip_encoder.py   # frozen CLIP text encoder wrapper
│   │   ├── image_encoder.py  # canvas CNN encoder
│   │   ├── policy.py         # autoregressive transformer decoder
│   │   └── vla.py            # DrawingVLA (full model)
│   └── training/
│       └── train.py          # training loop + TrainingConfig
├── pyproject.toml            # project metadata and dependencies
└── uv.lock                   # locked dependency versions
```

## Setup

Requires [uv](https://docs.astral.sh/uv/). Install it if you don't have it:

```bash
pip install uv
```

Then clone and sync:

```bash
git clone https://github.com/zpreator/drawing-VLA
cd drawing-VLA
uv sync
```

This creates a `.venv`, installs all dependencies (including CUDA-enabled PyTorch), and installs the project packages as editable.

## Quick start

```bash
# Run training (generates procedural data then trains)
uv run python src/training/train.py

# Or activate the venv and use python directly
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
python src/training/train.py
```

## Design highlights

- **Action space:** x and y discretized into 128 bins each (matching canvas resolution), binary pen up/down, plus a learned STOP token — 259 tokens total.
- **Model v1:** frozen CLIP ViT-B/32 text encoder + small CNN canvas encoder + 4-layer transformer decoder policy. ~7.5M trainable parameters, fits on an RTX 3070 (8 GB).
- **Training:** behavior cloning on procedurally generated square and circle trajectories.
- **Stretch goals:** sim-to-real camera matching; tic-tac-toe with a Gemma backbone.
