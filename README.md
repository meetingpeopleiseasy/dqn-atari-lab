# dqn-atari-lab

Educational reproduction of DQN (Mnih et al., 2013, "Playing Atari with Deep
Reinforcement Learning") on Atari Breakout.

This is an unfinished project preview. The training and evaluation pipeline
is implemented and the 100k baseline has independent evaluation results, but
the 500k run's checkpoint is currently inaccessible and independent 500k
evaluation was not completed.

<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./assets/demos/dqn_median_episode.gif" alt="100k DQN episode" width="270">
        <br>
        <sub>100k DQN agent playing (median episode)</sub>
      </td>
      <td align="center">
        <img src="./assets/demos/random_median_episode.gif" alt="Random policy episode" width="270">
        <br>
        <sub>Random policy playing (median episode)</sub>
      </td>
    </tr>
  </table>
</p>

<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./assets/figures/chart_training_mean.png" alt="Training mean reward" width="400">
        <br>
        <sub>Training mean reward</sub>
      </td>
      <td align="center">
        <img src="./assets/figures/chart_rolling_mean.png" alt="Rolling mean reward" width="400">
        <br>
        <sub>Rolling mean reward</sub>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="./assets/figures/chart_evaluation_comparison.png" alt="Evaluation comparison" width="400">
        <br>
        <sub>Evaluation comparison</sub>
      </td>
      <td align="center">
        <img src="./assets/figures/chart_greedy_actions.png" alt="Greedy actions" width="400">
        <br>
        <sub>Greedy actions</sub>
      </td>
    </tr>
  </table>
</p>

## Objective

Build and evaluate a plain DQN agent for `ALE/Breakout-v5`, covering
preprocessing, frame stacking, replay, target network, epsilon-greedy
training, independent evaluation, instrumentation, and checkpointing. The
project is educational and is not intended to reproduce published DQN scores.

## Environment and algorithm

- Environment: `ALE/Breakout-v5`, observation `Box(0,255,(210,160,3),uint8)`,
  action space `Discrete(4)` (NOOP, FIRE, RIGHT, LEFT), ALE defaults
  `frameskip=4` and `repeat_action_probability=0.25`.
- Observation pipeline: RGB -> Rec.601 luminance -> bilinear 84x84 -> uint8.
- State: four-frame stack `(4, 84, 84)`, zero-padded at episode start.
- Network: `Conv(4,32,8,4)`, `Conv(32,64,4,2)`, `Conv(64,64,3,1)`, flatten,
  `Linear(3136,512)`, `Linear(512,4)`, all with ReLU.
- Training: Huber loss, Adam, gradient clipping, reward clipping to sign,
  epsilon-greedy exploration, frozen target network, uniform replay.
- No Double DQN, Dueling, or Prioritized Replay.

## Repository structure

```text
dqn-atari-lab/
├── README.md
├── configs/             experiment configurations
├── src/dqn_atari/       DQN implementation (package)
├── scripts/             training / evaluation / random-baseline entry points
├── tests/               unit tests
├── outputs/             original experiment evidence
│   ├── runs/            100k run and a local partial crash run
│   ├── evaluations/     100k evaluation and an exploration diagnostic
│   ├── logs/            random-policy episode log
│   └── videos/          random-policy video and frame array
├── assets/
│   ├── figures/         derived result charts
│   └── demos/           selected median-episode GIFs
├── docs/
│   ├── ARTIFACT_STATUS.md
│   ├── FINAL_EXPERIMENT_REPORT.md
│   └── experiment_notes/  detailed stage and audit reports
└── notebooks/           Colab GPU migration notebook
```

## Setup

Requires Python 3.10+ (developed and tested on Python 3.12).

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch: `requirements.txt` lists `torch` without a CUDA wheel, so plain pip
installs the CPU build. If you need CUDA, install the matching PyTorch build
first and then the rest of the dependencies:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Choose the `cuXXX` index that matches your CUDA version; do not pin a specific
CUDA wheel in `requirements.txt`.

ROMs: `gymnasium[atari,accept-rom-license]` installs the Atari ROMs for local
use after you accept the license. Alternatively, supply your own legally
obtained ROMs as described in the ALE/Gymnasium documentation. This repository
does not distribute ROM files.

Development: `pip install -r requirements-dev.txt` currently only pulls the
runtime requirements; the test suite uses the standard-library `unittest`
module.

## Running the tests

```bash
python -m unittest tests.test_train_loop -v
python -m unittest tests.test_core -v
python -m unittest tests.test_stage32 -v
python -m unittest tests.test_evaluation -v
```

On some CPUs a PyTorch/MKL AVX-512 SIGILL can occur; setting
`MKL_ENABLE_INSTRUCTIONS=AVX` has avoided it in local tests but is not a
guaranteed production fix.

## Training

```bash
python scripts/train_breakout.py \
  --config configs/breakout_formal.json \
  --device auto
```

Configurations:

- `configs/breakout.json` — default/smoke configuration (`max_steps=1000`).
- `configs/breakout_formal.json` — 100k-step formal baseline.
- `configs/breakout_extended_500k.json` — 500k-step extended run.

Results are written under `outputs/runs/` by default.

## Evaluation

```bash
python scripts/evaluate_breakout.py \
  --checkpoint <path>/weights_step_XXXXX.pt \
  --config configs/breakout_formal.json \
  --episodes 20 --seed 1234 \
  --output-dir outputs/evaluations --record-video
```

Evaluation uses a fixed base seed (default 1234) with matched seeds for the
DQN and Random baselines. Greedy DQN evaluation uses `epsilon=0`.

## Life-loss restart evaluation

A separate protocol keeps the DQN policy unchanged but adds an
environment-level restart rule: every episode starts with one forced FIRE, and
a further single FIRE is issued immediately after a policy action loses a life
while neither `terminated` nor `truncated` is set.

```bash
python scripts/evaluate_breakout_life_restart.py \
  --checkpoint outputs/runs/run_20261202_032514/checkpoints/weights_final_step_500000.pt \
  --config outputs/runs/run_20261202_032514/config.json \
  --episodes 20 --seed 1234 \
  --device auto \
  --eval-id eval_500k_life_restart \
  --bootstrap-iters 2000
```

The script writes `episode_results.csv` (with `initial_forced_fire`,
`life_loss_count`, `forced_restart_count`, `policy_steps`, `forced_fire_steps`,
`final_lives`), `restart_events.csv`, and a `summary.json` tagged with the
restart protocol. It does not record videos because the existing replay helper
does not model life-loss restarts; median selection and figures can still be
derived from the summary and CSV.

## Experiment evidence

### 100k baseline (independent evaluation completed)

Extracted from the original archives:

- `outputs/runs/run_100k/` — config, metadata, summary, episode and training
  logs (CSV/JSON). Checkpoints are preserved locally under
  `outputs/runs/run_100k/checkpoints/` but are git-ignored.
- `outputs/evaluations/eval_100k/` — config, metadata, summary, per-episode
  results, and median-episode videos.

Key 100k results:

- 100,000 environment steps, 496 episodes, 90,001 optimizer updates,
  10 target-network updates.
- Training mean episode reward: 1.5766; final rolling mean reward: 1.71.
- Independent greedy evaluation (20 seeds 1234-1253): DQN greedy mean reward
  0.10 vs Random 1.40; DQN greedy zero-reward rate 90%.

The 100k greedy policy was dominated by FIRE and performed worse than Random,
so it is not a useful greedy policy.

### 500k extended training (independent evaluation not completed)

Training completed according to historical logs:

- 500,000 environment steps, 1,594 episodes, 490,001 optimizer updates,
  50 target-network updates.
- Training mean episode reward: 5.3808; last rolling mean reward: 19.65.

The 500k checkpoint is currently inaccessible, so independent greedy
evaluation of the 500k model was not completed. Training reward must not be
compared directly with independent evaluation reward. See
`docs/experiment_notes/` for details.

### Derived assets

- `assets/figures/` — training mean reward, rolling mean reward, evaluation
  comparison, and greedy action distribution, derived from the 100k run and
  evaluation data under `outputs/`.
- `assets/demos/` — selected median-episode GIFs (copies of the videos in
  `outputs/evaluations/eval_100k/videos/`).

## Known limitations

- CPU-only local runs can hit an intermittent PyTorch/MKL AVX-512 SIGILL.
- Training rewards are exploration-influenced and are not greedy-policy
  performance.
- The 100k greedy policy performed worse than Random.
- The 500k independent evaluation is missing (checkpoint inaccessible).
- 20 evaluation episodes are too few for strong statistical claims.

## ROMs

This repository does not include Atari ROM files. Install
`gymnasium[atari,accept-rom-license]` to obtain ROMs locally, or supply your
own legally obtained ROMs as described in the ALE/Gymnasium documentation.
