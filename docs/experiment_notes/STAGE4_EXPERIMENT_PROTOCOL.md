# Stage 4 — Formal Training & Evaluation Protocol

Status: protocol only. No formal training has been started. This document
defines the fixed configuration, seeds, budgets, evaluation protocol, output
locations, and the conclusions the run can and cannot support.

## 1. Current implementation audit

### 1.1 Training configuration

The default `configs/breakout.json` currently sets `max_steps=1000` and
`epsilon_decay_steps=250000`, which is a smoke-test configuration rather than a
formal run. A formal run must use a dedicated config file so the original
config is not modified.

Parameters and where they take effect:

- Environment: `ALE/Breakout-v5`, `frameskip=4`,
  `repeat_action_probability=0.25`, `full_action_space=False`,
  `max_num_frames_per_episode=108000` (from ALE defaults).
- Preprocessing: 84x84 grayscale, 4-frame stack.
- Replay: capacity and frame ring in `replay_buffer.py`.
- Learning rate, gamma, gradient clip: `agent.py`.
- Epsilon, learning starts, target update interval: `train.py`.
- Checkpoint interval and log interval: `scripts/train_breakout.py`.

### 1.2 Checkpoint behavior

- Checkpoints are saved at episode boundaries.
- Weights checkpoints contain online/target weights only.
- Resume checkpoints contain optimizer state, counters, and RNG state.
- ReplayBuffer is NOT saved unless `--save-replay-buffer` is set.
- Without replay buffer, resume is a warm-start, not full training-state
  recovery.

### 1.3 Logging and interruption

- `episode_log.csv` and `training_log.csv` are written and flushed
  incrementally.
- Summary is written on normal termination; already-flushed CSV rows survive
  an abnormal termination.

### 1.4 Evaluation independence

- `evaluate_breakout.py` creates its own environment and does not touch the
  training ReplayBuffer, optimizer, target network, or counters.
- DQN uses greedy `epsilon=0`.
- Random policy uses an independent per-episode NumPy RNG.
- DQN and Random use identical evaluation seeds.

### 1.5 Hardware and memory

- Current machine: CPU only, 4 logical cores, ~11.57 GiB RAM, PyTorch CPU
  build, no CUDA.
- ReplayBuffer at `replay_capacity=100000`: frame ring has
  `2*capacity + stack_size + 1 = 200005` 84x84 uint8 frames, approximately
  1.35 GiB.

## 2. Formal training configuration

The formal run uses `configs/breakout_formal.json`:

```json
{
  "env_id": "ALE/Breakout-v5",
  "image_size": [84, 84],
  "frame_stack_size": 4,
  "replay_capacity": 100000,
  "batch_size": 32,
  "learning_rate": 0.0001,
  "gamma": 0.99,
  "epsilon_start": 1.0,
  "epsilon_end": 0.1,
  "epsilon_decay_steps": 100000,
  "target_update_interval": 10000,
  "log_interval": 1000,
  "rolling_window": 100,
  "checkpoint_interval": 100,
  "save_replay_buffer": false,
  "learning_starts": 10000,
  "max_grad_norm": 10.0,
  "reward_clipping": true,
  "seed": 42,
  "device": "auto",
  "output_dir": "outputs/runs",
  "max_steps": 100000
}
```

## 3. Training seed

`42`.

## 4. Training budget and cost estimate

- Total environment steps: **100,000**.
- Learning starts: 10,000 steps.
- Epsilon decays linearly from 1.0 to 0.1 over the first 100,000 steps, so
  the run spends its early phase exploring and its late phase mostly
  exploiting.
- Target network updates every 10,000 steps.
- Checkpoints every 100 episodes.

Cost estimate: this is highly uncertain. On the current CPU-only machine,
100,000 steps is estimated to take roughly 3-10 hours depending on CPU
throughput. This estimate should be treated as a rough order of magnitude, not
a guarantee. If CPU throughput is too low, the preferred fallback is a Colab
GPU run using the same config with `device=auto`; no environment migration will
be performed in this stage.

What 100,000 steps can support: whether the trained policy shows any positive
learning signal relative to Random under a fixed evaluation protocol. It is
too small to support claims about near-human or published DQN performance, and
it cannot establish statistical significance.

## 5. Evaluation seeds and protocol

- Evaluation base seed: **1234** (separate from training seed 42).
- Episode count: **20**.
- Evaluation seeds:
  `1234, 1235, ..., 1253`.
- DQN and Random use this exact same seed list.
- Per-episode frame limit: default ALE
  `max_num_frames_per_episode=108000`; no override.
- Environment parameters: identical to training except
  `render_mode="rgb_array"` only for video replay.
- DQN: greedy `epsilon=0`, network in eval mode.
- Random: independent NumPy RNG with
  `random_policy_seed=1234`; episode i uses seed `1234 + i`.

Reported per episode:

- raw reward
- episode length
- terminated / truncated

Reported statistics per policy:

- n, mean, population std (ddof=0), median, min, max
- mean and population std of episode length
- terminated and truncated counts
- individual rewards

Paired comparison:

- per-seed `dqn_reward - random_reward`
- paired mean, median, and population std

Evaluation command after training:

```bash
python scripts/evaluate_breakout.py \
  --checkpoint <weights_checkpoint_path> \
  --config configs/breakout_formal.json \
  --episodes 20 \
  --seed 1234 \
  --output-dir outputs/evaluations \
  --record-video
```

## 6. Output directory plan

- Training run:
  `outputs/runs/run_<timestamp>/`
  containing `config.json`, `metadata.json`, `episode_log.csv`,
  `training_log.csv`, `summary.json`, and `checkpoints/`.
- Evaluation run:
  `outputs/evaluations/eval_<timestamp>/`
  containing `metadata.json`, `config.json`, `episode_results.csv`,
  `summary.json`, and `videos/`.

Existing Stage 1 artifacts in `outputs/logs/` and `outputs/videos/` are not
modified.

## 7. Technical risks

- CPU throughput may make 100,000 steps impractical within the desired wall
  time; if so, pause and switch to Colab GPU with the same config.
- With a 100,000-step budget, epsilon barely reaches 0.1 at the end, so
  evaluation measures a policy with limited exploitation.
- Replay memory is ~1.35 GiB, which fits this machine but should be monitored.
- The policy may not beat Random; this is an acceptable outcome to report.
- Resume without replay is warm-start only; the formal run should ideally run
  in one session or use `--save-replay-buffer` if resumption is required.

## 8. Conclusions the run can and cannot support

Can support:

- Whether the DQN policy's evaluation reward distribution shows a learning
  signal relative to the Random baseline under identical seeds.
- Qualitative observations from median-episode videos.

Cannot support:

- Claims of matching or approaching the 2013/2015 DQN paper results.
- Statistical significance from 20 episodes.
- Generalization guarantees to other Atari games or unseen seeds.
- Use of training episode rewards as evaluation performance.
