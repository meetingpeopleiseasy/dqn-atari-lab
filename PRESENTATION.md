# From Pixels to Policy: Reproducing DQN on Atari Breakout

Presenter notes are marked with `> NOTES`.

---

## 1. Title and project overview

**Central message:** We built and evaluated a plain DQN agent for Atari
Breakout, and learned that completing the training pipeline does not guarantee
a competent greedy policy.

- Problem: learn a policy from raw Atari pixels.
- Method: Deep Q-Network (DQN), inspired by Mnih et al. 2013.
- Scope: educational reproduction, not paper-level score matching.
- Outcome: 100k run exposed a weak greedy policy; 500k run improved training
  metrics but its final checkpoint was lost before independent evaluation.

> NOTES: Keep this slide short. The story is about pipeline correctness and
> diagnosis, not a state-of-the-art score.

---

## 2. Why Atari Breakout and DQN?

- Breakout has a clear success signal: clear bricks, keep the ball alive.
- Discrete actions: NOOP, FIRE, RIGHT, LEFT.
- Raw observations are high-dimensional images, making it a good test for
  convolutional value-function approximation.
- DQN is a canonical deep RL algorithm that is simple enough to implement and
  rich enough to reveal both algorithm and engineering issues.

---

## 3. Reinforcement learning task formulation

- State: the last four preprocessed frames.
- Action: one of four ALE actions.
- Reward: raw game score increments.
- Goal: maximize discounted return.
- Evaluation: greedy `epsilon=0` on fixed, matched seeds.

Two reward concepts must not be confused:

- Training episode reward is collected under epsilon-greedy exploration.
- Independent evaluation reward is collected from a fixed greedy policy.

---

## 4. DQN architecture and algorithm flow

### Architecture

```mermaid
flowchart LR
  A[Raw Atari RGB 210x160x3] --> B[Luminance + 84x84]
  B --> C[4-frame stack 4x84x84]
  C --> D[CNN]
  D --> E[Q-values for 4 actions]
  E --> F[epsilon-greedy action]
```

Network:

- Conv(4,32,8,4) + ReLU
- Conv(32,64,4,2) + ReLU
- Conv(64,64,3,1) + ReLU
- Flatten -> Linear(3136,512) + ReLU -> Linear(512,4)

### Training loop

```mermaid
flowchart LR
  A[Environment step] --> B[Replay buffer]
  B --> C[Uniform minibatch]
  C --> D[Online Q]
  D --> E[TD target from target network]
  E --> F[Huber loss]
  F --> G[Adam update]
  G --> H[Periodic target network copy]
```

---

## 5. Engineering implementation and project structure

- `src/dqn_atari/network.py`: CNN Q-network.
- `src/dqn_atari/preprocessing.py`: grayscale, resize, frame stack.
- `src/dqn_atari/replay_buffer.py`: frame-index replay.
- `src/dqn_atari/agent.py`: online/target networks and optimizer.
- `src/dqn_atari/train.py`: training loop and epsilon schedule.
- `src/dqn_atari/evaluation.py`: independent evaluation.
- `src/dqn_atari/instrumentation.py`, `checkpoint.py`, `completion.py`.
- `scripts/train_breakout.py`, `scripts/evaluate_breakout.py`.

Engineering highlights:

- episode-aware replay with frame IDs;
- terminated vs truncated separated;
- incremental CSV logging and metadata;
- weights-only vs training-resume checkpoints;
- matched-seed DQN/Random evaluation.

---

## 6. First experiment: 100k baseline

![Mean training reward](assets/chart_training_mean.png)

![Final rolling mean reward](assets/chart_rolling_mean.png)

Verified facts:

- 100,000 environment steps
- 90,001 optimizer updates
- 10 target-network updates
- 496 episodes
- training mean reward 1.5766
- final rolling mean reward 1.71

> NOTES: These are training metrics. They are not independent evaluation
> performance.

---

## 7. Independent evaluation: DQN versus Random

![Evaluation comparison](assets/chart_evaluation_comparison.png)

20 matched seeds, 1234–1253:

- DQN greedy mean reward: 0.10
- Random mean reward: 1.40
- DQN zero-reward rate: 90%
- DQN mean episode length: 126.75

The latest available ordinary checkpoint at step 79,699 was used.

> NOTES: Random is a baseline, not a learned policy.

Qualitative examples from the median-reward episodes:

![Random policy median episode](assets/eval_100k/random_median_episode.gif)

![DQN policy median episode](assets/eval_100k/dqn_median_episode.gif)

> NOTES: These are median-selected examples, not statistical evidence of
> overall policy quality.

---

## 8. Failure diagnosis: exploration dependence and FIRE bias

![Greedy action distribution](assets/chart_greedy_actions.png)

Using the same 79,699-step checkpoint:

- greedy `epsilon=0`: mean reward 0.10
- diagnostic `epsilon=0.1`: mean reward 1.30

Inspected greedy rollouts:

- FIRE selected in ~97.3% of 366 steps
- action entropy 0.134
- mean top-1 minus top-2 Q margin ~0.002

Interpretation: the greedy policy was repetitive and depended on exploratory
actions to move the paddle.

---

## 9. Second experiment: 500k extended training

Changes:

- environment steps: 100,000 -> 500,000
- epsilon decay: 100,000 -> 300,000 steps
- everything else unchanged

Verified training metrics:

- 500,000 environment steps
- 490,001 optimizer updates
- 50 target-network updates
- 1,594 episodes
- training mean reward 5.3808
- last rolling mean reward 19.65
- completion status: completed

> NOTES: Training metrics improved. Independent greedy evaluation was not
> completed.

---

## 10. Training metrics comparison and visual evidence

![Mean training reward](assets/chart_training_mean.png)

![Final rolling mean reward](assets/chart_rolling_mean.png)

500k training reward improved substantially, but the 500k time-series logs and
final checkpoint are inaccessible, so a full training curve and independent
evaluation cannot be reproduced.

---

## 11. Limitations and lessons learned

- The 100k model was worse than Random in independent evaluation.
- The 500k model's independent evaluation is unavailable because its
  checkpoint was lost.
- Training reward is not independent evaluation reward.
- One median GIF is a qualitative example, not statistical evidence.
- Artifact persistence and verification must be part of the experiment
  protocol.

---

## 12. Future work and conclusion

Future work:

- Recover or retrain the 500k model and complete independent evaluation.
- Add periodic Drive/cloud backups for checkpoints.
- Consider Double DQN or longer epsilon decay only after verifying the
  current greedy behavior.

Conclusion: a completed training loop is necessary but not sufficient. Greedy
policy behavior must be evaluated independently, and checkpoint lifecycle
design is part of the experiment itself.

---

## Appendix: code excerpts

### CNN

`src/dqn_atari/network.py`, `DQN.forward`, lines 33-51.

```python
x = F.relu(self.conv1(x))
x = F.relu(self.conv2(x))
x = F.relu(self.conv3(x))
x = torch.flatten(x, start_dim=1)
x = F.relu(self.fc1(x))
return self.fc2(x)
```

Why it matters: this is the exact feature-to-Q-value mapping.

### Epsilon-greedy

`src/dqn_atari/agent.py`, `DQNAgent.select_action`, lines 88-98.

```python
if np.random.random() < float(epsilon):
    return int(np.random.randint(self.num_actions))

self.online.eval()
q_values = self.online(self._to_tensor(state))
return int(q_values.argmax(dim=1).item())
```

Why it matters: evaluation uses `epsilon=0`, so this branch must remain greedy.

### TD loss and optimization

`src/dqn_atari/agent.py`, `compute_loss_and_q` and `optimize_with_stats`,
lines 118-149.

```python
with torch.no_grad():
    next_q_values = self.target(next_states)
    best_next_q = next_q_values.max(dim=1).values
    targets = rewards + self.gamma * best_next_q * (1.0 - terminated)

return F.smooth_l1_loss(q_selected, targets), mean_online_q
```

Why it matters: only `terminated` zeroes the bootstrap; `truncated` does not.

### Target synchronization

`src/dqn_atari/agent.py`, `update_target`, lines 104-107.

```python
self.target.load_state_dict(self.online.state_dict())
self.target.eval()
```

Why it matters: the target network is a frozen periodic copy.

### Replay sampling

`src/dqn_atari/replay_buffer.py`, `sample`, line 202.

```python
indices = self._rng.sample(range(len(self._transitions)), batch_size)
```

Why it matters: uniform replay without replacement.

### Evaluation isolation

`src/dqn_atari/evaluation.py`, `evaluate_policy`, line 78.

```python
obs, info = env.reset(seed=int(seed))
```

Why it matters: every episode uses the fixed matched seed list.
