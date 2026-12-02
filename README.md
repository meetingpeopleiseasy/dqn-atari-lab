# dqn-atari-lab

**A Conditional Reproduction of Deep Q-Networks on Atari Breakout**

We implemented and trained a DQN agent for Atari Breakout, then diagnosed a
failure mode in which the greedy policy did not reliably initiate play after
losing a life. We introduced an explicit life-loss-triggered environment
restart protocol for evaluation. This restart mechanism is an evaluator
intervention, **not** part of the DQN policy. Under this protocol, the trained
agent outperformed a paired random baseline on all 20 seeds.

| DQN mean reward | Random mean reward | Paired seeds | DQN wins | Protocol |
| ---: | ---: | ---: | ---: | --- |
| 18.4 | 1.6 | 20 | 20/20 | Life-loss-triggered environment restart |

<p align="center">
  <table>
    <tr>
      <td align="center">
        <img src="./results/eval_500k_life_restart/videos/dqn_median_episode.gif" alt="DQN median episode" width="270">
        <br>
        <sub>DQN median episode (seed 1234, reward 19)</sub>
      </td>
      <td align="center">
        <img src="./results/eval_500k_life_restart/videos/random_median_episode.gif" alt="Random median episode" width="270">
        <br>
        <sub>Random median episode (seed 1237, reward 1)</sub>
      </td>
    </tr>
  </table>
</p>

## 1. Project Overview

This is a conditional reproduction of DQN on Atari Breakout, not a full
replication of the original paper's Atari benchmark or its reported scores.
The focus is the full engineering loop: environment setup, a trainable DQN
pipeline, diagnosis of a policy/environment interaction failure, a transparent
evaluation protocol, and independent verification of the final result.

The headline result is conditional: under an explicit life-loss-triggered
restart protocol provided by the evaluator, the 500k-step DQN outperformed a
paired random baseline on 20/20 seeds. The restart protocol does not make the
policy smarter; it removes an environment-level barrier to measuring what the
policy learned.

## 2. Background

Mnih et al. introduced Deep Q-Networks, combining convolutional feature
extraction from raw pixels with experience replay and a periodically updated
target network to learn action-value functions directly from Atari frames. The
work first appeared as an arXiv preprint in 2013 and was later published in
Nature in 2015. Atari remains a canonical benchmark because it offers a shared,
high-dimensional perception problem with a standardized reward signal.

## 3. Method

- Environment: `ALE/Breakout-v5`, 4 discrete actions (NOOP, FIRE, RIGHT, LEFT),
  ALE defaults `frameskip=4` and `repeat_action_probability=0.25`.
- Observation: RGB (210, 160, 3) -> Rec.601 luminance -> bilinear 84x84 uint8.
- State: a 4-frame stack, zero-padded at episode start.
- Network: `Conv(4,32,8,4)`, `Conv(32,64,4,2)`, `Conv(64,64,3,1)`, flatten,
  `Linear(3136,512)`, `Linear(512,4)`, ReLU activations.
- Action selection: epsilon-greedy with linear epsilon decay.
- Training: uniform replay buffer (capacity 100k), target network updated every
  10k steps, Adam optimizer, Huber loss, reward clipping to sign, gradient
  clipping.
- Termination semantics: `terminated` (true game over) masks the bootstrap in
  the Bellman target; `truncated` (time/step limit) does not.
- Baseline: a Random policy using an independent seeded NumPy RNG.

The Bellman target, TD loss, and epsilon-greedy selection are:

$$
y_t = r_t + \gamma (1 - d_t) \cdot \max_{a'} Q_{\theta^-}(s_{t+1}, a')
$$

$$
L(\theta) = \mathbb{E}_{(s,a,r,s',d) \sim \mathcal{D}}
\left[ \text{Huber}\left( y_t - Q_\theta(s,a) \right) \right]
$$

$$
a_t =
\left\{
\begin{array}{ll}
\text{random action} & \text{with probability } \varepsilon_t \\
\arg\max_a Q_\theta(s_t, a) & \text{otherwise}
\end{array}
\right.
$$

> **Note:** Double DQN, Dueling DQN, and Prioritized Replay are **not** implemented.

## 4. Implementation

- `src/dqn_atari/` — preprocessing, replay buffer, network, agent, training
  loop, evaluation, instrumentation, checkpointing.
- `scripts/` — training, evaluation, life-restart evaluation, plotting, and
  post-processing entry points.
- `tests/` — unit tests using fake environments.
- `configs/` — the actual run configurations.

## 5. Training

The formal run `run_20261202_032514` (Kaggle GPU) completed:

- 500,000 environment steps
- 490,001 optimization steps
- 50 target-network updates
- 1,558 episodes
- elapsed time about 4,955 seconds
- mean episode reward about 5.48
- final rolling mean reward 18.58

### Problem 1 — Environment and dependency setup

The pipeline initially did not run out of the box. Getting it executable
required sorting out Gymnasium/ALE registration, PyTorch/CUDA compatibility,
and dependency management. On Kaggle we deliberately avoid a blanket
`pip install -r requirements.txt` so an existing CUDA-enabled PyTorch is not
overwritten; only genuinely missing pieces are installed.

### Problem 2 — Training and checkpoint diagnosis

An earlier 100k-step baseline performed worse than Random under unassisted
greedy evaluation. Extending training to 500k steps helped, but one 500k run
on Colab lost its checkpoint to an environment problem. The final checkpoint
was retrained on Kaggle and saved as `run_20261202_032514`. None of this
engineering work is presented as an algorithmic contribution.

## 6. Evaluation Protocols

| Protocol | Initial FIRE | Life-loss FIRE | Purpose |
|---|---|---|---|
| Original greedy | No | No | Test the unassisted policy |
| Forced start | Yes | No | Isolate the initial launch failure |
| Life restart | Yes | Yes | Evaluate play under an explicit restart protocol |

- Original greedy evaluation showed the DQN could not reliably FIRE from the
  initial waiting state; it sometimes fixed on NOOP/RIGHT behavior.
- A forced-start diagnostic showed that after an external FIRE the game could
  proceed and the policy collected reward.
- The life-restart protocol forces one FIRE after every detected life loss
  (`lives_after < lives_before` and episode still active). The same rule is
  applied to DQN and Random. The FIRE is an evaluator intervention, never a
  policy-selected action.

Reset -> initialize frame stack -> forced FIRE -> policy action -> observe
transition -> check lives -> if life lost and episode active: forced FIRE ->
update frame stack -> resume policy -> episode termination.

## 7. Results

Formal evaluation: 20 paired episodes, seeds 1234-1253, life-restart protocol.

| Metric | DQN | Random |
|---|---:|---:|
| Episodes | 20 | 20 |
| Mean reward | 18.4 | 1.6 |
| Median reward | 19.0 | 1.5 |
| Std reward | 6.2 | 1.28 |
| Min reward | 9 | 0 |
| Max reward | 30 | 4 |
| Mean episode length | 651.3 | 191.5 |
| Terminated | 20 | 20 |
| Truncated | 0 | 0 |

Paired comparison (DQN - Random):

- mean difference: 16.8
- median difference: 16.0
- std difference: 6.10
- DQN wins / draws / Random wins: 20 / 0 / 0
- paired percentile bootstrap 95% CI: [14.25, 19.45]

The 95% interval is a descriptive paired bootstrap interval over n=20 paired
seeds, not a claim of broad statistical significance. The result is
conditional on the declared restart protocol and the limited sample.

<p align="center">
  <img src="./results/eval_500k_life_restart/plots/reward_distribution.png" alt="Reward distribution (DQN vs Random)" width="640">
</p>

**Reward distribution (DQN vs Random):** DQN rewards range from 9 to 30 and are
consistently higher; Random rewards are concentrated at 0-4.

<p align="center">
  <img src="./results/eval_500k_life_restart/plots/policy_reward_comparison.png" alt="DQN vs Random per-seed reward" width="640">
</p>

**DQN vs Random per-seed reward:** DQN exceeds Random on every paired seed.

<p align="center">
  <img src="./results/eval_500k_life_restart/plots/paired_differences.png" alt="Paired per-seed differences (DQN - Random)" width="640">
</p>

**Paired per-seed differences (DQN - Random):** every difference is positive,
so DQN wins all 20 seeds.

### Median episode selection

Selected from the full original reward list (closest to median, ties broken by
earliest episode index):

- DQN: median 19.0, episode 1, seed 1234, reward 19, deviation 0.0.
- Random: median 1.5, episode 4, seed 1237, reward 1, deviation 0.5.

Both median episodes were replayed under the same protocol and matched the
original evaluation exactly (`video_replay_audit.csv`).

## 8. Visualizations

The median-episode GIFs are shown near the top of this README, and the three
result figures are embedded in the Results section. All files are also
available in `results/eval_500k_life_restart/`.

## 9. Limitations

- The policy has not learned reliable autonomous FIRE/restart after a life is
  lost.
- The final evaluation depends on the external life-restart protocol.
- 20 paired seeds cannot cover all Atari stochasticity.
- 500k environment steps is far smaller than the original paper's training
  scale; scores are not comparable to the published benchmark.
- The value here is pipeline implementation, engineering diagnosis, transparent
  evaluation, and conditional capability verification, not algorithmic novelty.

## 10. Reproducibility

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # install PyTorch for your CPU/CUDA first
python -m unittest tests.test_train_loop tests.test_core tests.test_stage32 tests.test_evaluation tests.test_life_restart
```

Training and evaluation commands are documented in `docs/experiment_notes/` and
in the scripts themselves. ROMs must be obtained by the user (the
`accept-rom-license` extra or a legally supplied ROM).

## 11. Repository Structure

```text
dqn-atari-lab/
├── README.md
├── configs/            experiment configurations
├── src/dqn_atari/      DQN implementation
├── scripts/            training / evaluation / plotting entry points
├── tests/              unit tests
├── outputs/            original experiment evidence (full records)
├── results/            curated public-facing artifacts
├── assets/             derived charts and demos
├── docs/               reports and experiment notes
├── notebooks/          Colab migration notebook
└── reports/            LaTeX technical report
```

## 12. References

- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control
  through deep reinforcement learning. *Nature*, 518(7540), 529-533.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2013). Playing Atari with Deep
  Reinforcement Learning. arXiv:1312.5602.

## Results file index

`results/eval_500k_life_restart/`:

- `summary.json` — per-policy statistics, paired comparison, bootstrap CI, and
  the restart-protocol metadata.
- `episode_results.csv` — every episode's reward, length, termination, and
  restart diagnostics.
- `restart_events.csv` — every forced life-loss restart event.
- `median_selection.csv` — the selected median episode per policy.
- `video_replay_audit.csv` — replay-vs-original consistency audit.
- `visualization_metadata.json` — provenance and runtime versions.
- `plots/` — reward distribution, comparison, and paired-difference figures.
- `videos/` — DQN and Random median-episode GIFs.
