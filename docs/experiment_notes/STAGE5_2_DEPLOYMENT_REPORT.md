# Stage 5.2 — Package and Deploy Extended Training

Packaging and local verification are complete. No formal training or
evaluation was run.

## Archive

- Path: `/home/friedrich/Projects/rl-atari/dqn-atari-lab-stage5.2.zip`
- Size: 43 KB
- SHA-256:
  `54c19a5132d9fa7cbfb421c6c4fb7e8517ee285e2842f652f2db97749a4e9992`

The archive contains 25 files:

- `src/dqn_atari/` (including `completion.py`)
- `scripts/`
- `configs/breakout_extended_500k.json`
- `tests/`
- `README.md`
- `STAGE5_1_PREPARATION_REPORT.md`

Excluded:

- historical `outputs/`
- all checkpoints and evaluation videos/results
- `__pycache__` and `.pyc`
- `.venv`
- `reference/`
- old zip files

No Atari ROM files are included.

## Local verification

- `breakout_formal.json` remains unchanged.
- `breakout_extended_500k.json` differs from the formal config only in:
  - `max_steps`: 100000 -> 500000
  - `epsilon_decay_steps`: 100000 -> 300000
- The training entry point can parse the extended configuration.
- The complete test suite passed with `MKL_ENABLE_INSTRUCTIONS=AVX` to avoid
  the known local CPU AVX-512 dispatch SIGILL:
  - `tests.test_train_loop`: OK (9)
  - `tests.test_core`: OK (23)
  - `tests.test_stage32`: OK (12)
  - `tests.test_evaluation`: OK (16)

## Colab deployment steps

Direct Google Drive upload is not available from this environment. The archive
is ready for manual upload.

On Colab:

1. Upload `dqn-atari-lab-stage5.2.zip`.
2. Extract into a new isolated directory, not over the previous 100k run or
   Stage 4 artifacts.
3. Check Python, CUDA, GPU, Gymnasium, ALE, and PyTorch versions.
4. Install only necessary dependencies.
5. Run the complete test suite.
6. Optionally run a lightweight environment/checkpoint-pipeline smoke test.

The 500k training command is intentionally not executed here and should be run
only after explicit approval:

```bash
python scripts/train_breakout.py \
  --config configs/breakout_extended_500k.json \
  --device cuda \
  --output-dir /content/drive/MyDrive/dqn_runs
```

## Stop condition

No 500k training, formal evaluation, hyperparameter tuning, or checkpoint
generation was performed.
