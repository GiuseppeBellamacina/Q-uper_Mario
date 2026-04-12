# 🍄 Q-uper Mario

A **Dueling Double DQN** agent that learns to play Super Mario Bros from scratch using reinforcement learning.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Demo

| **World 1-1**                             | **World 1-4**                             |
| ----------------------------------------- | ----------------------------------------- |
| ![Playing world 1-1](assets/mario1-1.gif) | ![Playing world 1-4](assets/mario1-4.gif) |

## Features

- **Dueling Double DQN** — separate Value and Advantage streams for better Q-value estimation
- **Progressive levels** — clears a stage → advances to the next; dies → back to 1-1
- **Parallel training** — N subprocess emulators for ~Nx speedup
- **Live training view** — watch Mario learn in real time with adjustable speed
- **Rich logging** — CSV + JSON metrics, level tracking, x-position, flag counts
- **Full checkpointing** — model + optimizer + step counter; resume anytime
- **GPU support** — CUDA acceleration out of the box

## Project Structure

```text
Q-uper Mario/
├── src/
│   ├── agent.py          # Mario agent (Dueling DDQN + replay buffer)
│   ├── environment.py    # Env wrappers, progressive levels, parallel envs
│   ├── model.py          # DuelingNet CNN architecture
│   ├── logger.py         # CSV/JSON metrics + auto-plots
│   └── patches.py        # NumPy/nes_py compatibility fixes
├── train.py              # Headless training (single env)
├── train_fast.py         # Parallel training (N envs, ~Nx faster)
├── train_live.py         # Live training with game window + speed control
├── watch.py              # Watch a trained agent play
├── evaluate.py           # Evaluate checkpoint + record video
├── record_video.py       # Record MP4/GIF from checkpoint
├── plot_metrics.py       # Plot training metrics from log dir
├── main.ipynb            # Original interactive notebook
└── pyproject.toml        # uv/pip project config (CUDA 13.0)
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) (recommended) or pip.

```bash
# Clone and install
cd "Q-uper Mario"
uv sync
```

> **GPU**: The project is configured for CUDA 13.0 by default. Edit `pyproject.toml` to change the CUDA version (e.g. `cu124`, `cu118`).

To verify GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Training

### ⚡ Fast parallel training (recommended)

Runs N emulators in parallel subprocesses. Best throughput.

```bash
# 12 parallel envs — ideal for i7-14700KF (20 cores)
uv run python train_fast.py --episodes 10000 --n-envs 12

# Fewer cores? Adjust accordingly
uv run python train_fast.py --episodes 10000 --n-envs 6
```

### 🖥️ Headless single-env training

```bash
uv run python train.py --episodes 5000
```

### 🎮 Live training (watch Mario learn)

Opens a game window so you can see Mario play while training.

```bash
# Normal speed
uv run python train_live.py --episodes 500

# Slow motion (great for studying behavior)
uv run python train_live.py --episodes 500 --speed 0.5

# Fast forward
uv run python train_live.py --episodes 500 --speed 4.0
```

### Resume training

All scripts support `--resume`:

```bash
uv run python train_fast.py --resume checkpoints/.../mario_latest.chkpt --episodes 5000 --n-envs 12
```

## Watching & Evaluation

### Watch a trained agent play

```bash
uv run python watch.py --checkpoint checkpoints/.../mario_best.chkpt --episodes 3
```

### Evaluate with stats

```bash
uv run python evaluate.py --checkpoint checkpoints/.../mario_best.chkpt --episodes 10
```

### Record video

```bash
# MP4
uv run python record_video.py --checkpoint checkpoints/.../mario_best.chkpt --output mario.mp4

# GIF
uv run python record_video.py --checkpoint checkpoints/.../mario_best.chkpt --output mario.gif --format gif
```

### Plot training metrics

```bash
uv run python plot_metrics.py --log-dir checkpoints/2026-04-10T16-00-00/ --show
```

## How It Works

### Architecture

The agent uses a **Dueling Double DQN**:

$$Q(s, a) = V(s) + A(s, a) - \frac{1}{|A|}\sum_{a'} A(s, a')$$

- **CNN backbone**: 3 conv layers extract spatial features from 4 stacked 84×84 grayscale frames
- **Value stream** $V(s)$: estimates how good a state is
- **Advantage stream** $A(s,a)$: estimates the relative advantage of each action
- **Double DQN**: online network selects actions, target network evaluates them (reduces overestimation)

### Training Loop

1. Mario observes 4 stacked frames → chooses action (ε-greedy)
2. Environment returns next state + reward
3. Transition stored in **replay buffer** (100k capacity)
4. Every 3 steps: sample batch of 64, compute TD loss, backprop with gradient clipping
5. Every 10k steps: sync target network ← online network
6. ε decays from 1.0 → 0.02 over training

### Progressive Levels

- Starts at World 1-1
- Flag reached → +500 bonus reward → advance to next stage
- Death → reset to 1-1
- 32 total stages (8 worlds × 4 stages)

### Action Space

Uses `COMPLEX_MOVEMENT` (12 actions): right, left, jump, sprint, crouch, and combinations.

## Estimated Training Times

On **i7-14700KF + RTX 4070 Super**:

| Mode                          | 10k episodes |
| ----------------------------- | ------------ |
| `train_fast.py` (12 envs)     | ~2-3 hours   |
| `train.py` (single env)       | ~15-20 hours |
| `train_live.py` (with window) | ~25-30 hours |

## Checkpoints

Saved in `checkpoints/<timestamp>/`:

| File                    | Description                   |
| ----------------------- | ----------------------------- |
| `mario_best.chkpt`      | Highest single-episode reward |
| `mario_latest.chkpt`    | Last checkpoint (Ctrl+C safe) |
| `mario_step_N.chkpt`    | Auto-saved every 50k steps    |
| `log.csv`               | Per-episode metrics           |
| `metrics.json`          | Full history (for resume)     |
| `training_overview.png` | Auto-updated 2×2 plot         |
