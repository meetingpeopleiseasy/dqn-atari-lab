# Stage 4.3 — Training–Evaluation Consistency Audit

Training run zip was located at
`/home/friedrich/Projects/rl-atari/run_20261201_084446.zip` and extracted to
`/tmp/run_20261201_084446` for read-only analysis. The evaluation zip
`eval_20261201_092634.zip` was located at the repository root and extracted to
`/tmp/eval_20261201_092634` for read-only analysis.

## A. Findings

### Confirmed facts

- Training completed 100000 environment steps, 496 episodes, 90001 optimizer
  updates, and 10 target-network updates (summary.json).
- Training all-episode mean raw reward: 1.5766.
- Final rolling mean (window 100): 1.71.
- Latest ordinary weights checkpoint: `weights_step_79699.pt`.
- No `weights_step_100000.pt` exists.
- `checkpoint_interval=100` is measured in episodes, and checkpoints are only
  written at episode boundaries.

### Verified from the evaluation zip

- Evaluation checkpoint: `weights_step_79699.pt`, global step 79699.
- Base seed: 1234; 20 matched seeds.
- Environment spec identical to training.
- DQN evaluation was greedy (epsilon=0) according to evaluation metadata and
  source; actual per-episode records are available.

## B. Training reward analysis

Source: `episode_log.csv` in the extracted run.

| Section | n | mean | median | std | min | max | zero % | mean length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 124 | 1.629 | 1.5 | 1.291 | 0 | 6 | 20.2 | 199.65 |
| Q2 | 124 | 1.452 | 1.0 | 1.346 | 0 | 5 | 30.6 | 197.06 |
| Q3 | 124 | 1.621 | 1.5 | 1.310 | 0 | 6 | 22.6 | 204.24 |
| Q4 | 124 | 1.605 | 1.0 | 1.402 | 0 | 8 | 21.8 | 205.50 |

All episodes:

- mean 1.5766
- median 1.0
- std 1.3357
- min 0
- max 8
- zero-reward proportion 23.8%

Rolling statistics (window 100):

- rolling mean: 1.0 -> 1.71, max 1.833
- rolling median: 1.0 -> 1.5, max 2.0

Interpretation:

- Reward improvement is not broad-based. The four section means are almost
  flat (1.45–1.63), and the rolling median stays between 1.0 and 2.0.
- The only reward=8 episode occurs at episode 452 and does not drive the final
  rolling mean.
- Episode lengths stay around 200 steps throughout and show no meaningful
  trend.
- Training reward is exploration-influenced and is near the reported Random
  evaluation mean (1.40), so the training curve provides little evidence of a
  learned greedy policy.

### B2. Evaluation reward analysis

Source: `episode_results.csv` in `eval_20261201_092634`.

DQN greedy (20 seeds):

- rewards: 18 episodes at 0.0; episodes 16 and 20 at 1.0
- mean 0.10, median 0.0, std 0.3078, max 1.0
- episode lengths: mostly 122; the two non-zero episodes are 168 and 171
- all episodes end with `terminated=True`, `truncated=False`

Random (same 20 seeds):

- mean 1.40, median 1.0, std 1.1877, max 4.0
- episode lengths range 129–313, mean 190.35

Paired differences:

- mean difference: -1.30
- median difference: -1.0
- per-seed differences:
  `-1,-2,0,-2,-1,0,-1,-1,-1,-1,0,0,-1,-2,-4,-2,-2,-3,0,-2`

Interpretation:

- DQN greedy is near-zero on 18/20 episodes and dies much earlier than Random.
- This is consistent with a deterministic policy that has collapsed to a poor
  action pattern at 79699 steps, not merely a small sampling difference.

## C. Epsilon schedule

Implementation: linear decay from 1.0 to 0.1 over 100000 global environment
steps, computed before action selection.

Actual logged epsilon in `training_log.csv`:

- step 1000: 0.991009
- step 98000: 0.118009
- step 99000: 0.109009
- step 100000: 0.100009

The logged values agree with the linear formula.

Mathematical values at checkpoint steps:

| step | epsilon |
|---:|---:|
| 0 | 1.0 |
| 10000 | 0.91 |
| 19737 | 0.822367 |
| 39317 | 0.646147 |
| 60273 | 0.457543 |
| 79699 | 0.282709 |
| 100000 | 0.1 |

`learning_starts=10000` affects when optimization begins, not epsilon decay.

## D. Checkpoint lifecycle

Checkpoint internals were inspected statically with `torch.load(..., weights_only=False)`.

| file | type | global step | episode | optimizer | replay | online/target |
|---|---|---:|---:|---:|---:|---:|
| weights_step_19737.pt | weights | 19737 | n/a | no | no | yes |
| resume_episode_100.pt | training_resume | 19737 | 100 | yes | no | yes |
| weights_step_39317.pt | weights | 39317 | n/a | no | no | yes |
| resume_episode_200.pt | training_resume | 39317 | 200 | yes | no | yes |
| weights_step_60273.pt | weights | 60273 | n/a | no | no | yes |
| resume_episode_300.pt | training_resume | 60273 | 300 | yes | no | yes |
| weights_step_79699.pt | weights | 79699 | n/a | no | no | yes |
| resume_episode_400.pt | training_resume | 79699 | 400 | yes | no | yes |

Why the ordinary weights checkpoints are at 19737 / 39317 / 60273 / 79699:

- They are saved when `episode % 100 == 0` at the episode boundary.
- Each boundary's `global_step` is the cumulative step at that moment.

Why there is no `weights_step_100000.pt`:

- The final episode is number 496, which is not a multiple of 100, so the
  checkpoint callback does not fire at 100000.
- This is expected under the current episode-based policy but is a lifecycle
  gap: the final trained model was not checkpointed.

`resume_episode_400.pt`:

- Type is `training_resume`, `replay_included=False`.
- It stores optimizer state, counters, and RNG state, but not ReplayBuffer.
- It represents episode 400 / step 79699, not the 100000-step endpoint.

## E. Training–evaluation gap

Ranked explanations:

1. **Greedy policy collapse / no usable learning at 79699 steps.**
   DQN greedy scores zero on 18/20 episodes and dies much earlier than Random.
   Training reward is flat and exploration-heavy. This is the strongest
   explanation.
2. **Training reward is not greedy-policy performance.**
   Training uses epsilon-greedy exploration and records raw reward, so its
   ~1.58 mean is not comparable to greedy evaluation.
3. **Checkpoint lifecycle.**
   Evaluation used the 79699-step checkpoint because no 100000-step weights
   checkpoint was saved. The final trained policy was never evaluated.
4. **Protocol mismatch.**
   No source-level mismatch was found, and the evaluation metadata now
   confirms identical environment spec, matched seeds, checkpoint step, and
   greedy DQN. This explanation is no longer supported by available evidence.

## F. Recommended next experiment

Smallest discriminator, not executed here:

- Use the already-saved `weights_step_79699.pt`.
- On the same fixed evaluation seeds, evaluate two policies:
  - greedy (`epsilon=0`)
  - light exploration (`epsilon=0.1`)

Given the evaluated DQN is near-zero and dies early, a single discriminating
experiment is to evaluate `weights_step_79699.pt` with a small epsilon (for
example 0.1) on the same seeds. If epsilon=0.1 recovers near Random/training
reward, the policy has some exploratory value but is greedy-brittle. If it
stays near zero, the model has not learned a useful policy at that step count.
