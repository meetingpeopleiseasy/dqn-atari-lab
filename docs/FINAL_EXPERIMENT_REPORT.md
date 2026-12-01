# Final Experiment Report — Atari Breakout DQN

This report freezes the current project state. No training or evaluation was
performed during closeout.

## 100k baseline

- Environment: `ALE/Breakout-v5`
- Global steps: 100,000
- Optimization steps: 90,001
- Target updates: 10
- Episodes: 496
- Training mean episode reward: 1.5766
- Last rolling mean reward: 1.71

Independent greedy evaluation used 20 matched seeds 1234–1253:

- DQN greedy mean reward: 0.10
- Random mean reward: 1.40
- DQN greedy zero-reward rate: 90%
- DQN greedy mean episode length: 126.75

The greedy policy was worse than Random and mostly selected FIRE. It should
not be considered a successful DQN result.

## Exploration-dependence diagnosis

Using the same 79,699-step checkpoint:

- greedy (epsilon=0): mean reward 0.10
- epsilon=0.1: mean reward 1.30

The large improvement under epsilon=0.1 shows the 100k checkpoint was
dependent on exploratory actions. A limited rollout found greedy action 1
(FIRE) 97.3% of the time and Q-values nearly constant (margin ~0.002). The
greedy policy was repetitive rather than a robust learned controller.

## 500k extended training

- Global steps: 500,000
- Optimization steps: 490,001
- Target updates: 50
- Episodes: 1,594
- Training mean episode reward: 5.3808
- Last rolling mean reward: 19.65
- Completion status: completed

Training metrics improved substantially, but independent greedy evaluation was
not completed because the 500k checkpoint is currently inaccessible. Training
reward is not equivalent to independent greedy evaluation.

## Key distinction

Training episode reward is collected under epsilon-greedy exploration and
records raw reward. Independent evaluation uses greedy `epsilon=0` on fixed
seeds. The two metrics cannot be treated as the same quantity.

## Conclusions supported by evidence

- The 100k model did not learn a useful greedy policy and performed worse than
  Random in independent evaluation.
- The 100k model's poor greedy behavior was associated with exploration
  dependence and repetitive action selection.
- The 500k run improved training reward, but its independent evaluation status
  is unknown.

## Conclusions not supported

- Claims that the 500k model passed independent evaluation.
- Claims that any model reproduces published DQN Breakout performance.
- Causal explanations beyond the audited evidence.
