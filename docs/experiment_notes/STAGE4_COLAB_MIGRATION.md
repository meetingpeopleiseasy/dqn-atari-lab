# Stage 4.1-C — Colab GPU Migration Preparation

This document prepares a Colab GPU migration for the formal 100,000-step
Breakout DQN run. It does not start formal training.

## 1. Local artifacts to preserve

Keep these unchanged:

- `outputs/runs/run_20261201_155155/`
- `STAGE4_CRASH_AUDIT.md`
- `STAGE4_CPU_COMPATIBILITY_REPORT.md`

The local partial run is not a formal checkpoint and must not be resumed.

## 2. Migration audit

### 2.1 Hardcoded paths

- No absolute user/home paths found in `src/`, `scripts/`, `configs/`, or
  `tests/`.
- Paths are relative to the project root using `Path(__file__).resolve()`.
- Output directories default to relative `outputs/runs` and
  `outputs/evaluations`.

Conclusion: the project is path-portable if the working directory is the
project root.

### 2.2 Dependency installation

The project needs:

- PyTorch (CUDA build on Colab)
- Gymnasium + `ale-py` + AutoROM
- NumPy
- imageio (+ ffmpeg for later video)

No local `requirements.txt` exists. The Colab notebook installs dependencies
directly.

### 2.3 ALE/Breakout-v5

Created with `gym.make("ALE/Breakout-v5", ...)` after
`gym.register_envs(ale_py)`. ROMs require accepting the Atari ROM license via
the `accept-rom-license` extra or AutoROM.

### 2.4 Version compatibility

Local versions are Gymnasium 1.4.0, ale-py 0.12.1, NumPy 2.5.5,
PyTorch 2.15.0+cpu. Colab should use recent compatible versions; the code uses
standard Gymnasium 5-tuple step API.

### 2.5 ReplayBuffer memory

ReplayBuffer stores frames in CPU NumPy arrays. On Colab this consumes system
RAM, not GPU VRAM. At capacity 100000 it reserves ~1.31 GiB of virtual address
space and uses less resident memory until filled.

### 2.6 CUDA usage

`DQNAgent` selects CUDA automatically when `device=None` and CUDA is available,
and moves network parameters and batch tensors to the selected device. Training
script can override with `--device cuda`.

### 2.7 Checkpoint portability

Weights checkpoints are saved with `torch.save` and loaded with
`map_location="cpu"`, so a Colab-saved checkpoint can be downloaded and loaded
locally on CPU for evaluation.

### 2.8 Working directory structure

Training and evaluation scripts add the project root to `sys.path` themselves.
Run commands from the project root.

## 3. Formal training configuration

Use exactly `configs/breakout_formal.json`:

- training seed: 42
- environment steps: 100000
- no temporary CPU-compatibility parameters

Device override is allowed (`--device cuda`); no algorithm hyperparameter is
changed.

## 4. Colab execution plan

See the accompanying `colab_dqn_breakout.ipynb` with these sections:

1. Environment setup
2. Dependency installation
3. GPU verification
4. Project validation
5. Smoke test
6. Formal training (not auto-run; must be started manually)
7. Output persistence and download

Prefer Google Drive for output persistence to avoid losing results when the
runtime disconnects.

## 5. Reproducibility record

Before formal training on Colab, record:

- Python version
- PyTorch version
- CUDA version
- GPU model
- Gymnasium / ALE / NumPy versions
- training seed 42
- final config content
- git commit hash if the project is under git
- start time and final global step

Checkpoint metadata already records device string; ensure it is the actual CUDA
device.
