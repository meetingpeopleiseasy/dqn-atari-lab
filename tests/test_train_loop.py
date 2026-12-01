"""Focused tests for the DQN training loop using fake environments."""

import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.replay_buffer import ReplayBuffer
from src.dqn_atari.train import linear_epsilon, train_breakout


def make_config(**overrides):
    config = {
        "frame_stack_size": 4,
        "image_size": [2, 2],
        "batch_size": 2,
        "learning_starts": 2,
        "epsilon_start": 1.0,
        "epsilon_end": 0.1,
        "epsilon_decay_steps": 10,
        "target_update_interval": 4,
        "reward_clipping": True,
    }
    config.update(overrides)
    return config


class FakeEnv:
    """Minimal Gymnasium-like environment with fixed per-step transitions."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.episode_idx = -1
        self.step_idx = 0
        self.actions = []

    def reset(self, seed=None):
        self.episode_idx += 1
        self.step_idx = 0
        return self.episodes[self.episode_idx][0], {}

    def step(self, action):
        self.actions.append(action)
        obs, reward, terminated, truncated = self.episodes[
            self.episode_idx
        ][1][self.step_idx]
        self.step_idx += 1
        return obs, reward, terminated, truncated, {}


class FakeAgent:
    def __init__(self, actions=None):
        self._actions = list(actions) if actions is not None else None
        self.optimize_calls = 0
        self.update_target_calls = 0
        self.selected_epsilons = []

    def select_action(self, state, epsilon):
        self.selected_epsilons.append(epsilon)
        if self._actions:
            return self._actions.pop(0)
        return 0

    def optimize(self, batch):
        self.optimize_calls += 1
        return 0.0

    def update_target(self):
        self.update_target_calls += 1


def frame(value, shape=(2, 2)):
    return np.full(shape, value, dtype=np.uint8)


class EpsilonScheduleTests(unittest.TestCase):
    def test_linear_decay(self):
        self.assertEqual(linear_epsilon(0, 1.0, 0.1, 10), 1.0)
        self.assertAlmostEqual(linear_epsilon(5, 1.0, 0.1, 10), 0.55)
        self.assertAlmostEqual(linear_epsilon(10, 1.0, 0.1, 10), 0.1)
        self.assertAlmostEqual(linear_epsilon(11, 1.0, 0.1, 10), 0.1)
        self.assertAlmostEqual(linear_epsilon(3, 1.0, 0.1, 0), 0.1)

    def test_first_action_uses_epsilon_at_step_zero(self):
        episodes = [
            (
                frame(0),
                [
                    (frame(1), 1.0, False, False),
                    (frame(2), 1.0, False, True),
                ],
            )
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        train_breakout(
            env,
            agent,
            buffer,
            make_config(epsilon_start=1.0, epsilon_end=0.1,
                        epsilon_decay_steps=10),
            max_env_steps=2,
            progress_every=None,
        )

        self.assertEqual(agent.selected_epsilons[0], 1.0)
        self.assertAlmostEqual(
            agent.selected_epsilons[1], linear_epsilon(1, 1.0, 0.1, 10)
        )


class EpisodeLifecycleTests(unittest.TestCase):
    def test_episode_boundaries_and_termination_flags(self):
        episodes = [
            (
                frame(10),
                [
                    (frame(20), 1.0, False, False),
                    (frame(30), 0.0, True, False),
                ],
            ),
            (
                frame(40),
                [(frame(50), 1.0, False, True)],
            ),
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent(actions=[0, 1, 2])

        metrics = train_breakout(
            env,
            agent,
            buffer,
            make_config(),
            max_env_steps=3,
            progress_every=None,
        )

        # 2 episodes -> reset obs + 2 step obs + reset obs + 1 step obs = 5.
        self.assertEqual(buffer._next_frame_id, 5)
        self.assertEqual(len(buffer), 3)
        self.assertEqual(metrics["episodes"], 2)

        transitions = list(buffer._transitions)
        self.assertEqual(
            [t[5] for t in transitions], [0, 0, 3]
        )  # episode_start_id
        self.assertEqual(
            [t[4] for t in transitions], [False, True, False]
        )  # terminated only
        for s_end, action, reward, ns_end, done, ep_start in transitions:
            self.assertEqual(ns_end, s_end + 1)
            self.assertGreaterEqual(s_end, ep_start)


class WarmupTests(unittest.TestCase):
    def test_optimization_starts_after_stored_transitions(self):
        episodes = [
            (
                frame(0),
                [(frame(i + 1), 1.0, False, False) for i in range(5)],
            )
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        metrics = train_breakout(
            env,
            agent,
            buffer,
            make_config(learning_starts=3, batch_size=2,
                        target_update_interval=100),
            max_env_steps=5,
            progress_every=None,
        )

        self.assertEqual(len(buffer), 5)
        self.assertEqual(len(metrics["losses"]), 3)
        self.assertEqual(agent.optimize_calls, 3)

    def test_no_optimization_before_warmup(self):
        episodes = [
            (
                frame(0),
                [(frame(i + 1), 1.0, False, False) for i in range(3)],
            )
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        metrics = train_breakout(
            env,
            agent,
            buffer,
            make_config(learning_starts=100, batch_size=1),
            max_env_steps=3,
            progress_every=None,
        )

        self.assertEqual(agent.optimize_calls, 0)
        self.assertEqual(metrics["losses"], [])

    def test_training_stops_mid_episode_at_max_steps(self):
        episodes = [
            (
                frame(0),
                [
                    (frame(i + 1), 1.0, False, False)
                    for i in range(10)
                ],
            )
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        metrics = train_breakout(
            env,
            agent,
            buffer,
            make_config(learning_starts=100, batch_size=1),
            max_env_steps=5,
            progress_every=None,
        )

        self.assertEqual(metrics["global_step"], 5)
        self.assertEqual(metrics["episode_count"], 1)
        self.assertEqual(metrics["episode_lengths"], [5])


class TargetUpdateSchedulingTests(unittest.TestCase):
    def test_updates_at_global_interval_across_episodes(self):
        episodes = [
            (
                frame(0),
                [
                    (frame(10 + i), 0.0, False, i == 2)
                    for i in range(3)
                ],
            ),
            (
                frame(20),
                [
                    (frame(30 + i), 0.0, False, i == 2)
                    for i in range(3)
                ],
            ),
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        train_breakout(
            env,
            agent,
            buffer,
            make_config(learning_starts=1, batch_size=1,
                        target_update_interval=3),
            max_env_steps=6,
            progress_every=None,
        )

        # Updates at global steps 3 and 6, even across the episode boundary.
        self.assertEqual(agent.update_target_calls, 2)
        self.assertEqual(agent.optimize_calls, 6)

    def test_update_uses_global_clock_without_making_up_missed_interval(self):
        episodes = [
            (
                frame(0),
                [
                    (frame(10 + i), 0.0, False, i == 8)
                    for i in range(9)
                ],
            )
        ]
        env = FakeEnv(episodes)
        buffer = ReplayBuffer(
            capacity=32, stack_size=4, frame_size=(2, 2), seed=0
        )
        agent = FakeAgent()

        metrics = train_breakout(
            env,
            agent,
            buffer,
            make_config(learning_starts=5, batch_size=1,
                        target_update_interval=4),
            max_env_steps=9,
            progress_every=None,
        )

        # Warm-up ends at step 5, but the first aligned interval step is 8.
        self.assertEqual(metrics["target_update_steps"], [8])
        self.assertEqual(agent.update_target_calls, 1)


class TargetBootstrapTests(unittest.TestCase):
    class FixedQNet(nn.Module):
        def __init__(self, values):
            super().__init__()
            self.register_buffer(
                "values", torch.tensor(values, dtype=torch.float32)
            )

        def forward(self, x):
            return self.values.expand(x.shape[0], -1)

    def test_terminated_masks_bootstrap(self):
        agent = DQNAgent(
            num_actions=4,
            in_channels=4,
            learning_rate=1e-4,
            gamma=0.99,
            device="cpu",
        )
        agent.online = self.FixedQNet([3.0, 4.0, 5.0, 6.0])
        agent.target = self.FixedQNet([1.0, 1.0, 7.0, 1.0])

        batch = {
            "states": torch.zeros((2, 4, 84, 84)),
            "actions": torch.tensor([0, 1]),
            "rewards": torch.tensor([2.0, 2.0]),
            "next_states": torch.zeros((2, 4, 84, 84)),
            "terminated": torch.tensor([0.0, 1.0]),
        }

        q_selected = torch.tensor([3.0, 4.0])
        targets = torch.tensor([2.0 + 0.99 * 7.0, 2.0])
        expected = F.smooth_l1_loss(q_selected, targets)

        self.assertAlmostEqual(
            float(agent.compute_loss(batch).item()),
            float(expected.item()),
            places=5,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
