# Stage 4.2 — Evaluation Seed Protocol Audit and Fix

This document records the seed-handling audit and minimal fixes. No formal
evaluation was run and no checkpoint was selected.

## 1. Findings before the fix

- `env.reset(seed=ep_seed)` was already called for every episode in
  `evaluate_policy`.
- DQN and Random already used the same `evaluation_seeds` list.
- Random already used `np.random.default_rng(random_policy_seed + episode_index)`.
- DQN was already greedy with `epsilon=0`.
- Evaluation did not modify training state.
- Metadata already recorded `evaluation_seeds` and `random_policy_seed`, but
  not an explicit `base_seed`.

Issues found:

1. If `--seed` was omitted, the script silently fell back to `42` (the training
   seed), which is not the Stage 4.0 evaluation base seed.
2. `--episodes=0` or negative values were accepted by argparse and would have
   produced an empty or invalid seed list.
3. The seed list was generated without validating signed 64-bit overflow.
4. Metadata did not record the checkpoint file identifier.

## 2. Changes made

- Added `build_evaluation_seeds(base_seed, episodes)` in
  `src/dqn_atari/evaluation.py`. It requires a positive episode count and
  rejects ranges outside signed 64-bit limits.
- `scripts/evaluate_breakout.py` now requires an explicit `--seed`. If omitted,
  it fails with a clear parser error telling the user to pass `--seed 1234`.
- `--episodes` must be positive; otherwise the script fails with a parser error.
- The seed list is generated through `build_evaluation_seeds`.
- Metadata now includes `base_seed` and `checkpoint_identifier`.

No training algorithm, environment ID, preprocessing, frame stack, episode
limit, or policy behavior was changed. `breakout_formal.json` was not modified.

## 3. Tests

Added or updated tests in `tests/test_evaluation.py`:

- `build_evaluation_seeds` produces `[base_seed, base_seed+1, ...]`.
- Non-positive episode counts raise `ValueError`.
- Signed 64-bit overflow raises `ValueError`.
- Every episode actually resets the environment with its corresponding seed.
- DQN and Random receive the same environment seed sequence.
- Missing `--seed` CLI invocation fails clearly instead of producing a
  `TypeError`.

Full regression results:

- `tests.test_train_loop`: OK
- `tests.test_core`: OK
- `tests.test_stage32`: OK
- `tests.test_evaluation`: OK (16 tests)

## 4. Unresolved protocol limitations

- The Stage 4.0 frozen base seed `1234` is documented in
  `STAGE4_EXPERIMENT_PROTOCOL.md` but not stored in a machine-readable
  evaluation config. The CLI therefore requires the user to pass `--seed 1234`
  explicitly.
- The evaluation checkpoint metadata records `checkpoint_identifier` as the
  checkpoint filename, not a cryptographic hash.
