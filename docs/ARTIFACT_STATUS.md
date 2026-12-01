# Artifact Status

Updated during repository reorganization (2026-12-01). This file records what
experiment evidence exists and where it lives in the reorganized tree.

## Original experiment evidence in `outputs/`

- 100k training run, extracted from `run_20261201_084446.zip`:
  - `outputs/runs/run_100k/` — config, metadata, summary, episode and
    training CSVs, plus `checkpoints/` (weights and resume `.pt` files, kept
    locally and git-ignored).
- 100k evaluation, extracted from `eval_20261201_092634.zip`:
  - `outputs/evaluations/eval_100k/` — config, metadata, summary, per-episode
    CSV, and `videos/` (median-episode GIFs).
- Local partial crash run:
  - `outputs/runs/run_20261201_155155/`
- Local exploration diagnostic:
  - `outputs/evaluations/eval_exploration_20261201_175414/`
- Stage 1 random-policy artifacts:
  - `outputs/logs/random_breakout.json`
  - `outputs/videos/random_breakout.gif`
  - `outputs/videos/random_breakout_frames.npz`

## Derived assets

- `assets/figures/` — result charts.
- `assets/demos/` — selected median-episode GIFs (copies of the originals in
  `outputs/evaluations/eval_100k/videos/`).

## Source, configs, tests, docs

- Source: `src/dqn_atari/`
- Scripts: `scripts/`
- Configs: `configs/breakout.json`, `configs/breakout_formal.json`,
  `configs/breakout_extended_500k.json`
- Tests: `tests/`
- Notebook: `notebooks/colab_dqn_breakout.ipynb`
- Reports: `docs/ARTIFACT_STATUS.md`, `docs/FINAL_EXPERIMENT_REPORT.md`
- Stage/audit notes: `docs/experiment_notes/`

## Archive locations (outside the repository)

The original archives remain outside the repository root, as siblings of
`dqn-atari-lab/`:

- `run_20261201_084446.zip`
- `eval_20261201_092634.zip`
- `dqn-atari-lab.zip`
- `dqn-atari-lab-stage4.2.zip`
- `dqn-atari-lab-stage5.2.zip`

These are kept for local history and must not be committed.

## Missing

- 500k training checkpoint(s): inaccessible.
- 500k independent greedy evaluation: not completed.

The missing artifacts must not be treated as present.
