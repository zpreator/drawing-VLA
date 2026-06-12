# Drawing-VLA Design Document

## 1. Project Overview

Train a custom Vision-Language-Action (VLA) model to control a "3D printer with a pen" — a robot with three output dimensions per step: `x`, `y`, and `pen_up/down`. The model takes a natural-language instruction (e.g., "draw a square") plus the current canvas image, and outputs the next action. Training and initial inference operate in a simulated 2D canvas; stretch goals include sim-to-real transfer with a camera-equipped real printer and more complex tasks like "play the optimal next move in tic-tac-toe."

---

## 2. Action Space

Actions are **discretized** into integer tokens, following the VLA tokenization paradigm established by RT-2 and OpenVLA. Per step the model produces three tokens followed by an optional STOP:

| Token | Range | Meaning |
|-------|-------|---------|
| `x_bin` | 0–127 | Target x position (maps 1:1 to canvas pixel column) |
| `y_bin` | 0–127 | Target y position (maps 1:1 to canvas pixel row) |
| `pen` | {`PEN_UP`, `PEN_DOWN`} | Whether the pen touches the canvas on this move |
| `STOP` | special | Terminates the episode |

**Vocabulary layout** (flat integer space, 259 tokens total):

```
0..127   → x bins
128..255 → y bins
256      → PEN_UP
257      → PEN_DOWN
258      → STOP
```

The policy autoregressively produces the sequence:
```
[x₀, y₀, pen₀,  x₁, y₁, pen₁,  …,  STOP]
```

The simulator draws a line segment from the previous `(x, y)` to the current `(x, y)` when `pen == PEN_DOWN`.

**Why 128 bins?** Matches the 128×128 canvas resolution exactly — each bin corresponds to one pixel column/row, giving maximum precision without over-discretizing. At the maximum circle radius (40 px), a 32-segment approximation has ~8 px segment lengths, well within single-bin precision.

**Why a learned STOP token?** Real-world VLAs don't run for a fixed number of steps; they stop when the task is complete. Using a STOP token lets the model learn task completion rather than relying on external step counters. The max-steps budget (§3) is a *training/batching convenience*, not a fundamental constraint — the model's own STOP signal is the true termination criterion.

---

## 3. Observation Space

| Field | Shape | Type | Notes |
|-------|-------|------|-------|
| Canvas image | `(3, 128, 128)` | `float32 [0, 1]` | RGB, white background, black strokes |
| Instruction | `str` | text | e.g., "draw a square" |

The canvas is re-rendered and fed back to the model each step (closed-loop / iterative inference). It accumulates all strokes drawn so far, giving the model a complete history of what has been drawn without any additional state encoding.

**Max step budget:** 100 steps per episode during training. This is a practical batching choice (fixed-length sequences simplify GPU training), not a fundamental VLA limitation. A square requires ~6 steps and a circle (32-segment approximation) requires ~34 steps — both well under the budget.

---

## 4. Simulator

### 4.1 Canvas Renderer (`src/simulator/canvas.py`)

`SimCanvas` maintains a 128×128 RGB numpy array (white background, black strokes). On each `step(x, y, pen_down)` call, it draws a 1-pixel-wide line segment from the previous position to `(x, y)` using `PIL.ImageDraw.Draw.line`. The updated canvas is returned as a `(H, W, 3)` uint8 array.

Key methods:
- `reset() -> np.ndarray` — clear to white, return initial observation
- `step(x, y, pen_down) -> np.ndarray` — apply one action, return updated canvas
- `get_observation() -> np.ndarray` — return current canvas without advancing state
- `to_pil() -> Image` — convenience for visualization

### 4.2 Trajectory Generator (`src/simulator/trajectory.py`)

Parametric generators produce ground-truth action sequences with randomized geometry, returning `(instruction_text, [Action])`:

**Square:**
- Random side length: 20–80 px
- Random position within canvas (no clipping)
- Sequence: `move_to_corner (pen_up)` → `trace 4 edges (pen_down)` → `STOP`
- Steps: ~6

**Circle:**
- Random radius: 10–40 px, random center with margin = radius+1
- Approximated with 32 line segments (configurable)
- Sequence: `move_to_start (pen_up)` → `32 arc segments (pen_down)` → `STOP`
- Steps: ~34

Future shapes (not yet implemented): triangle, line segment, spiral.

---

## 5. Model Architecture

### 5.1 V1: Frozen CLIP + CNN Encoder + Transformer Policy

Designed to fit comfortably in **8 GB VRAM** (RTX 3070). Estimated VRAM usage: ~2–3 GB during training.

```
Instruction str
       │
  [CLIP Text Encoder]   ← frozen ViT-B/32 via open_clip, output=512
       │ (B, 512)
       ├─────────────────────────────────────────────────────┐
                                                             │
Canvas (B, 3, 128, 128)                                      │
       │                                                     │
  [CanvasCNNEncoder]    ← 5 conv blocks, output=256          │
       │ (B, 256)                                            │
       └─────────────────────────────────────────────────────┘
                     cat → (B, 768)
                     Linear(768, 256) → context (B, 256)
                              │
               [ActionTransformerDecoder]
                 4 layers, 8 heads, embed_dim=256
                 causal self-attn + cross-attn on context
                              │
                        (B, T, 259)  logits
```

**CLIP Text Encoder (`src/model/clip_encoder.py`):**
- Model: `ViT-B-32` via `open_clip`
- Weights: frozen `openai` pretrained
- Output: 512-dim L2-normalized text embedding
- Frozen during all V1 training

**Canvas CNN Encoder (`src/model/image_encoder.py`):**
- 5 conv blocks: `Conv2d → BatchNorm2d → ReLU → MaxPool2d(2)`
- Channel progression: 3 → 32 → 64 → 128 → 256 → 256
- Spatial progression: 128 → 64 → 32 → 16 → 8 → 4
- Flattened 256×4×4 = 4096, then `Linear(4096, 256)`
- Output: 256-dim canvas feature vector

**ActionTransformerDecoder (`src/model/policy.py`):**
- Token embedding: `Embedding(259, 256)` + learned positional embeddings (max 300 positions)
- Context: `Linear(256, 256)` → single cross-attention memory token
- 4 × TransformerDecoderLayer: embed=256, heads=8, FFN dim=1024, causal mask
- Output head: `Linear(256, 259)` → logits over action vocabulary
- Causal mask prevents attending to future tokens during teacher-forced training

**DrawingVLA (`src/model/vla.py`):** Glues the three components together. `encode_context()` concatenates text and canvas features and projects to `policy_embed_dim`. `forward()` is teacher-forced training; `generate()` is autoregressive inference.

**Parameter count estimate:**
| Component | Params | Trainable |
|-----------|--------|-----------|
| CLIP ViT-B/32 text encoder | ~63M | No (frozen) |
| Canvas CNN encoder | ~2.5M | Yes |
| Context proj + policy transformer | ~5M | Yes |
| **Total trainable** | **~7.5M** | Yes |

### 5.2 V2 (Stretch Goal): Gemma Backbone

Replace the frozen CLIP + small transformer with a fine-tuned **Gemma-2B** language model as the backbone. Enables:
- Richer language understanding for complex instructions
- Chain-of-thought reasoning for the tic-tac-toe task: *"The board shows X at top-left, O at center — optimal move is bottom-right at position (85, 85)"*
- Multimodal fine-tuning with vision tokens interleaved with action tokens

Implementation approach: QLoRA (4-bit quantization + LoRA adapters) to fit Gemma-2B within 8 GB VRAM. The tic-tac-toe task is the primary driver for this milestone.

---

## 6. Training

### 6.1 Data Generation (`src/data/dataset.py`)

Episodes are generated procedurally by `generate_dataset()`:
1. Sample shape type and randomize geometry (random seed for reproducibility)
2. Compute ground-truth action sequence via trajectory generator
3. Step through `SimCanvas` to collect per-step canvas observations
4. Store `(canvas_t, instruction, tokens_t…T)` for each step `t`

This yields **closed-loop training data**: each step's canvas reflects all previous strokes, exactly matching inference behavior. Naïve open-loop data (canvas only at step 0) would create a distribution mismatch at inference time.

**Dataset size:** 5,000 episodes per shape × 2 shapes = 10,000 episodes. With ~6–34 steps per episode, this gives roughly 200,000 training step-observations.

### 6.2 Training Objective

**Behavior cloning** with **teacher forcing** and **cross-entropy loss** over the 259-token action vocabulary:

```
L = -Σ_t log P(token_t | canvas_0, instruction, token_{0..t-1})
```

All tokens in the sequence are predicted in parallel (teacher-forced) — one forward pass per episode step's prefix. `STOP` is treated as a regular token in the vocabulary, with a valid ground-truth label at the correct position.

**Optimizer:** AdamW, lr=1e-4, weight_decay=1e-4  
**Scheduler:** Linear warmup (500 steps) → cosine decay  
**Gradient clipping:** max norm 1.0  
**Epochs:** 50  
**Batch size:** 32  

### 6.3 Sequence Handling

Variable-length action sequences (square: ~18 tokens, circle: ~104 tokens including STOP) are padded to the batch maximum and masked in the loss with `ignore_index=-100`. Padding tokens do not contribute to the gradient.

Future optimization: sequence packing to avoid wasting compute on padding.

---

## 7. Evaluation

### 7.1 Quantitative Metrics

| Metric | Description |
|--------|-------------|
| Token accuracy | Fraction of action tokens predicted correctly (teacher-forced validation set) |
| Stop-token F1 | Precision/recall of STOP token placement |
| Shape IoU | IoU between rendered rollout and rasterized ground-truth shape (closed-loop inference) |
| Completion rate | Fraction of rollouts where STOP is emitted before `max_steps` |

### 7.2 Qualitative Evaluation

Render closed-loop inference rollouts on 100 held-out seeds per shape and visually inspect. Key questions:
- Does "draw a square" produce a recognizable closed square?
- Does it generalize to squares at novel sizes/positions unseen during training?
- Does "draw a circle" produce a smooth circle?
- What does the model produce for unseen instructions (e.g., "draw a triangle")?

### 7.3 Evaluation Protocol

Run closed-loop inference with `generate()` on held-out seeds (not seen during training). Score Shape IoU by rasterizing the target geometry and comparing pixel overlap with the rendered rollout. Log rollout GIFs for qualitative inspection.

---

## 8. Stretch Goals

### 8.1 Sim-to-Real Canvas Matching

Attach a downward-facing camera to the real printer and capture 128×128 frames of physical paper. Bridge the sim (clean rendered strokes) / real (noisy paper, variable ink) domain gap:

- **Simple:** random augmentations during sim training (noise, blur, brightness jitter)
- **Better:** adversarial domain adaptation (sim ↔ real discriminator on canvas features)
- **Best:** small real dataset + end-to-end fine-tuning of canvas encoder

Real inference loop: capture camera frame → resize/crop to 128×128 → encode as canvas observation → generate next action → command printer → repeat.

### 8.2 Tic-Tac-Toe (Complex Instruction + Camera Input)

Requires V2 (Gemma backbone). The model must:
1. Parse the board state from the camera image (9 cell classification: X / O / empty)
2. Reason about the optimal next move (minimax or lookup table)
3. Plan and execute the correct mark-drawing sequence at the right board position

Likely requires a multi-stage pipeline: vision parsing → LLM reasoning → VLA execution. The reasoning step benefits strongly from a capable language model backbone (motivation for V2).

---

## 9. Open Questions

1. **CNN vs. ViT canvas encoder:** A small ViT with 16×16 patches gives 64 tokens for a 128×128 image and may capture spatial structure better than the global-pool CNN. Worth ablating once the baseline is trained.

2. **Closed-loop re-encoding cost:** Re-encoding the canvas every step at inference is accurate but slow (~100 forward passes per episode). Could a recurrent state or keyframe approach reduce latency without hurting quality?

3. **Instruction augmentation:** We currently use fixed strings ("draw a square", "draw a circle"). Paraphrase augmentation ("make a square", "sketch a box") during training would improve robustness but risks confusing the fixed CLIP embeddings.

4. **RL fine-tuning:** After behavior cloning, can we use Shape IoU as a reward for RL fine-tuning (REINFORCE or PPO)? This could improve generalization to novel sizes/positions.

5. **Real-time speed target:** At 100 steps/episode with autoregressive generation on an RTX 3070, what is the wall-clock time per episode? Target: <5s for acceptable interactive use.

6. **Pen width and pressure:** Currently pen width is fixed at 1 pixel. A fourth action dimension (pressure/width) could enable richer drawings but complicates the action space.
