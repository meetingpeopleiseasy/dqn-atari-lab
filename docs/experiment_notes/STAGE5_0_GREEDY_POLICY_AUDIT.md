# Stage 5.0 — Greedy Policy Behavior Audit

Checkpoint audited:
`/tmp/run_20261201_084446/checkpoints/weights_step_79699.pt`

No training, checkpoint modification, or optimizer update was performed.

## A. Executive findings

Confirmed:

- The greedy policy at step 79699 is dominated by action 1 (FIRE): 97.3% of
  366 observed steps.
- Greedy Q-values are near-constant and tiny (0.036–0.056), with a very small
  top-1 vs top-2 margin (mean 0.002).
- The epsilon=0.1 policy selects action 1 only 88.4% of 715 steps, visits all
  four actions, and has much higher action entropy.
- The epsilon=0.1 improvement is consistent with occasional non-FIRE actions
  moving the paddle and prolonging episodes.
- Checkpoint parameters are finite and within ordinary magnitudes; no NaN or
  infinity was found.
- Implementation and checkpoint loading are internally consistent with the
  training/evaluation code paths.

Unresolved:

- Why Q-values remain so small and poorly separated after 79,699 steps.
- Whether a longer training run would improve greedy action selection or simply
  reinforce the same near-constant Q output.

## B. Implementation audit

| item | training | evaluation | finding |
|---|---|---|---|
| env ID | ALE/Breakout-v5 | ALE/Breakout-v5 | confirmed correct |
| observation | 210x160x3 RGB | same | confirmed correct |
| grayscale | Rec.601 luminance | same | confirmed correct |
| resize | 84x84 bilinear | same | confirmed correct |
| frame stack | 4 frames, zero-padding reset | same | confirmed correct |
| tensor layout | (4,84,84), normalized 0..1 | same | confirmed correct |
| network | DQN conv 8/4/3 | same | confirmed correct |
| action mapping | Discrete(4) direct indices | same | confirmed correct |
| greedy | epsilon-greedy during training | epsilon=0 argmax | confirmed correct |
| epsilon=0.1 | training schedule | diagnostic override | confirmed correct |
| checkpoint load | online+target weights | same | confirmed correct |

No preprocessing, frame-stack, action-mapping, or checkpoint-loading mismatch
was found.

## C. Checkpoint integrity

`weights_step_79699.pt`:

- type: `weights`
- global step: 79699
- num_actions: 4
- in_channels: 4
- online state: present (10 tensors)
- target state: present (10 tensors)
- optimizer state: absent (expected for weights checkpoint)
- replay state: absent (expected)

Parameter statistics:

- All floating-point tensors finite; no NaN or infinity.
- Magnitudes are small but normal for this network:
  - conv1 weight abs-mean 0.0469
  - conv3 weight abs-mean 0.0339
  - fc1 weight abs-mean 0.0159
  - fc2 weight abs-mean 0.0409
  - fc2 bias range 0.0065–0.0451
- No all-zero or constant tensor was observed.

The checkpoint loads successfully and is structurally compatible.

## D. Action behavior

Limited rollout: 3 episodes per condition, reset seeds 1234–1236.

Greedy (epsilon=0.0):

- observed steps: 366
- action frequencies:
  - action 0: 0.3%
  - action 1: 97.3%
  - action 2: 0.0%
  - action 3: 2.5%
- distinct actions: 3
- action entropy: 0.134
- dominant-action proportion: 0.973
- action changes per episode: 4, 5, 4

Epsilon=0.1:

- observed steps: 715
- action frequencies:
  - action 0: 3.9%
  - action 1: 88.4%
  - action 2: 4.9%
  - action 3: 2.8%
- distinct actions: 4
- action entropy: 0.484
- dominant-action proportion: 0.884
- action changes per episode: 54, 40, 49

Interpretation:

- Greedy is strongly dominated by action 1 and rarely changes action, while
  epsilon=0.1 changes action frequently.
- This is consistent with Breakout: action 1 (FIRE) alone does not move the
  paddle, so the ball is lost quickly; occasional RIGHT/LEFT actions keep the
  ball in play longer.

## E. Q-value behavior

Across greedy rollout steps:

- Q min: 0.036
- Q mean: 0.044
- Q max: 0.056
- mean top-1 minus top-2 margin: 0.002
- median margin: 0.002
- max margin: 0.005

Across epsilon=0.1 rollout steps:

- Q min: 0.028
- Q mean: 0.138
- Q max: 1.333
- mean margin: 0.003
- median margin: 0.003

Interpretation:

- Greedy Q-values are near-constant, so the argmax decision is numerically
  weak and effectively locked onto the action with the smallest positive bias.
- Q-value magnitudes are small, but magnitude alone does not determine policy
  quality.
- The tiny action margin explains why the policy appears repetitive and why a
  small amount of exploration produces much different behavior.

## F. Diagnosis

Ranked by evidential support:

1. **Insufficient learning at 79,699 steps.** The network has not learned
   strongly separated Q-values, and greedy collapses to a nearly constant
   action. This is the most direct explanation and is supported by flat
   training reward and tiny Q margins.
2. **Greedy action-selection pathology.** With near-constant Q-values, argmax
   amplifies a tiny numerical bias into a repetitive FIRE policy. This is
   supported by the 97.3% FIRE frequency and 0.002 margin.
3. **Q-value estimation pathology.** Q-values are near zero and poorly
   separated; this is likely a consequence of limited training rather than a
   separate bug, but it cannot be fully distinguished from insufficient
   training with current evidence.
4. **Preprocessing or action-mapping mismatch.** No evidence found; all
   inspected code paths match.
5. **Other verified implementation issues.** None identified.

## G. Recommendation for Stage 5.1

Recommended next step:

- Do not change preprocessing, action mapping, or DQN algorithm yet.
- Run a longer training budget with the same protocol, and ensure a final
  ordinary weights checkpoint is saved at the end of training.
- If a longer run remains greedy-dominated with near-zero Q margins, then
  investigate Q-value estimation/optimization rather than preprocessing.

This recommendation is not executed here.
