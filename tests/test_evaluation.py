"""Tests for the independent evaluation module."""

import copy
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.evaluation import (
    bootstrap_paired_difference_ci,
    build_evaluation_seeds,
    evaluate_policy,
    make_dqn_policy_factory,
    make_random_policy_factory,
    paired_comparison,
    record_episode,
    reward_distribution,
    select_median_episode,
    summarize_results,
)


class EvalFakeEnv:
    """Minimal env with fixed episode transitions."""

    def __init__(self, episodes):
        self.episodes = episodes
        self.episode_idx = -1
        self.step_idx = 0
        self.actions = []
        self.reset_seeds = []

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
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

    def close(self):
        pass


class FakeDQNAgent:
    def __init__(self, num_actions=4):
        self.num_actions = num_actions
        self.epsilons = []
        self.online = _FakeOnline()

    def select_action(self, state, epsilon):
        self.epsilons.append(float(epsilon))
        return 0


class _FakeOnline:
    def eval(self):
        pass


def deterministic_factory(episode_index):
    return lambda state: 0


class RenderableFakeEnv(EvalFakeEnv):
    def render(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)


def small_frame(value=0, shape=(2, 2)):
    return np.full(shape, value, dtype=np.uint8)


class PolicyBehaviorTests(unittest.TestCase):
    def test_dqn_policy_is_greedy(self):
        agent = FakeDQNAgent()
        env = EvalFakeEnv(
            [
                (
                    small_frame(),
                    [(small_frame(1), 0.0, False, True)],
                )
            ]
        )
        evaluate_policy(
            env,
            [10],
            make_dqn_policy_factory(agent),
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(agent.epsilons, [0.0])

    def test_dqn_evaluation_does_not_modify_parameters(self):
        agent = DQNAgent(
            num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
        )
        before = {
            name: param.detach().clone()
            for name, param in agent.online.named_parameters()
        }
        obs = np.zeros((84, 84), dtype=np.uint8)
        env = EvalFakeEnv([(obs, [(obs, 0.0, False, True)])])

        evaluate_policy(
            env,
            [0],
            make_dqn_policy_factory(agent),
            policy_name="dqn",
            stack_size=4,
            image_size=(84, 84),
        )

        for name, param in agent.online.named_parameters():
            self.assertTrue(torch.equal(param.detach(), before[name]))

    def test_random_policy_uses_legal_actions_and_seed(self):
        env1 = EvalFakeEnv(
            [
                (
                    small_frame(),
                    [
                        (small_frame(1), 0.0, False, False),
                        (small_frame(2), 0.0, False, True),
                    ],
                )
            ]
        )
        env2 = EvalFakeEnv(
            [
                (
                    small_frame(),
                    [
                        (small_frame(1), 0.0, False, False),
                        (small_frame(2), 0.0, False, True),
                    ],
                )
            ]
        )
        factory = make_random_policy_factory(random_policy_seed=7, num_actions=4)

        evaluate_policy(
            env1, [100], factory, policy_name="random",
            stack_size=4, image_size=(2, 2),
        )
        evaluate_policy(
            env2, [100], factory, policy_name="random",
            stack_size=4, image_size=(2, 2),
        )

        self.assertEqual(env1.actions, env2.actions)
        self.assertTrue(all(0 <= a < 4 for a in env1.actions))


class EvaluationIsolationTests(unittest.TestCase):
    def test_evaluation_does_not_touch_training_state(self):
        train_state = {
            "global_step": 17,
            "optimization_steps": 5,
            "target_updates": 2,
        }
        snapshot = dict(train_state)
        env = EvalFakeEnv([(small_frame(), [(small_frame(1), 1.0, True, False)])])
        evaluate_policy(
            env,
            [0],
            deterministic_factory,
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(train_state, snapshot)

    def test_frame_stack_resets_between_episodes(self):
        env = EvalFakeEnv(
            [
                (small_frame(10), [(small_frame(20), 1.0, True, False)]),
                (small_frame(30), [(small_frame(40), 2.0, False, True)]),
            ]
        )
        results = evaluate_policy(
            env,
            [0, 1],
            deterministic_factory,
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual([r["episode_reward"] for r in results], [1.0, 2.0])
        self.assertEqual([r["end_reason"] for r in results], ["terminated", "truncated"])


class StatisticsTests(unittest.TestCase):
    def test_summary_matches_individual_records(self):
        results = [
            {
                "policy": "x", "episode": i + 1, "seed": i,
                "episode_reward": float(r), "episode_length": 2,
                "terminated": False, "truncated": True,
            }
            for i, r in enumerate([1.0, 2.0, 3.0, 4.0])
        ]
        summary = summarize_results(results)
        self.assertEqual(summary["n_episodes"], 4)
        self.assertEqual(summary["mean_reward"], 2.5)
        self.assertAlmostEqual(summary["median_reward"], 2.5)
        self.assertAlmostEqual(summary["std_reward"], np.std([1, 2, 3, 4], ddof=0))
        self.assertEqual(summary["min_reward"], 1.0)
        self.assertEqual(summary["max_reward"], 4.0)
        self.assertEqual(summary["truncated_count"], 4)
        self.assertEqual(summary["individual_rewards"], [1.0, 2.0, 3.0, 4.0])

    def test_paired_comparison(self):
        dqn = [
            {"episode": 1, "seed": 10, "episode_reward": 3.0},
            {"episode": 2, "seed": 11, "episode_reward": 5.0},
        ]
        random = [
            {"episode": 1, "seed": 10, "episode_reward": 1.0},
            {"episode": 2, "seed": 11, "episode_reward": 2.0},
        ]
        paired = paired_comparison(dqn, random)
        self.assertEqual(paired["per_seed_differences"], [2.0, 3.0])
        self.assertEqual(paired["mean_difference"], 2.5)
        self.assertEqual(paired["median_difference"], 2.5)
        self.assertAlmostEqual(paired["std_difference"], 0.5)


class DistributionAndBootstrapTests(unittest.TestCase):
    def test_reward_distribution_counts(self):
        results = [
            {"episode_reward": 1.0},
            {"episode_reward": 1.0},
            {"episode_reward": 2.0},
        ]
        dist = reward_distribution(results)
        self.assertEqual(dist["n_distinct"], 2)
        self.assertEqual(
            dist["counts"],
            [{"reward": 1.0, "count": 2}, {"reward": 2.0, "count": 1}],
        )

    def test_summary_includes_length_extremes_and_distribution(self):
        results = [
            {
                "policy": "x",
                "episode": i + 1,
                "seed": i,
                "episode_reward": float(1 + (i % 2)),
                "episode_length": 100 + i,
                "terminated": False,
                "truncated": True,
            }
            for i in range(4)
        ]
        summary = summarize_results(results)
        self.assertEqual(summary["min_episode_length"], 100)
        self.assertEqual(summary["max_episode_length"], 103)
        self.assertEqual(summary["median_episode_length"], 101.5)
        self.assertEqual(summary["reward_distribution"]["n_distinct"], 2)

    def test_paired_comparison_win_counts(self):
        dqn = [
            {"episode": 1, "seed": 10, "episode_reward": 3.0},
            {"episode": 2, "seed": 11, "episode_reward": 1.0},
            {"episode": 3, "seed": 12, "episode_reward": 2.0},
        ]
        random = [
            {"episode": 1, "seed": 10, "episode_reward": 1.0},
            {"episode": 2, "seed": 11, "episode_reward": 1.0},
            {"episode": 3, "seed": 12, "episode_reward": 2.0},
        ]
        paired = paired_comparison(dqn, random)
        self.assertEqual(paired["seeds"], [10, 11, 12])
        self.assertEqual(paired["n_pairs"], 3)
        self.assertEqual(paired["dqn_wins"], 1)
        self.assertEqual(paired["draws"], 2)
        self.assertEqual(paired["random_wins"], 0)

    def test_bootstrap_ci_deterministic_and_bounded(self):
        dqn = [
            {"seed": 1234 + i, "episode_reward": float(i % 3)}
            for i in range(20)
        ]
        random = [
            {"seed": 1234 + i, "episode_reward": float(i % 2)}
            for i in range(20)
        ]
        ci1 = bootstrap_paired_difference_ci(
            dqn, random, n_bootstrap=500, confidence=0.95, seed=0
        )
        ci2 = bootstrap_paired_difference_ci(
            dqn, random, n_bootstrap=500, confidence=0.95, seed=0
        )
        self.assertEqual(ci1["ci_low"], ci2["ci_low"])
        self.assertEqual(ci1["ci_high"], ci2["ci_high"])
        self.assertLessEqual(ci1["ci_low"], ci1["ci_high"])
        self.assertEqual(ci1["n_bootstrap"], 500)
        self.assertEqual(ci1["n_pairs"], 20)
        self.assertEqual(ci1["confidence"], 0.95)
        self.assertEqual(ci1["method"], "paired percentile bootstrap")

    def test_bootstrap_ci_rejects_invalid_inputs(self):
        dqn = [{"seed": 1, "episode_reward": 1.0}]
        random = [{"seed": 1, "episode_reward": 0.0}]
        with self.assertRaises(ValueError):
            bootstrap_paired_difference_ci(dqn, random, n_bootstrap=0)
        with self.assertRaises(ValueError):
            bootstrap_paired_difference_ci(dqn, random, confidence=1.0)


class SeedHandlingTests(unittest.TestCase):
    def test_build_seeds(self):
        self.assertEqual(build_evaluation_seeds(1234, 3), [1234, 1235, 1236])

    def test_non_positive_episodes_rejected(self):
        with self.assertRaises(ValueError):
            build_evaluation_seeds(1234, 0)

    def test_seed_overflow_rejected(self):
        with self.assertRaises(ValueError):
            build_evaluation_seeds(2**63 - 1, 2)

    def test_every_episode_uses_its_seed(self):
        env = EvalFakeEnv(
            [
                (small_frame(), [(small_frame(1), 0.0, True, False)]),
                (small_frame(), [(small_frame(2), 0.0, True, False)]),
            ]
        )
        evaluate_policy(
            env,
            [10, 11],
            deterministic_factory,
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(env.reset_seeds, [10, 11])

    def test_dqn_and_random_receive_same_seed_sequence(self):
        env_dqn = EvalFakeEnv(
            [
                (small_frame(), [(small_frame(1), 0.0, True, False)]),
                (small_frame(), [(small_frame(2), 0.0, True, False)]),
            ]
        )
        env_random = EvalFakeEnv(
            [
                (small_frame(), [(small_frame(1), 0.0, True, False)]),
                (small_frame(), [(small_frame(2), 0.0, True, False)]),
            ]
        )
        seeds = [10, 11]
        evaluate_policy(
            env_dqn,
            seeds,
            deterministic_factory,
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        evaluate_policy(
            env_random,
            seeds,
            make_random_policy_factory(7, 4),
            policy_name="random",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(env_dqn.reset_seeds, [10, 11])
        self.assertEqual(env_random.reset_seeds, [10, 11])

    def test_missing_seed_cli_fails_clearly(self):
        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/evaluate_breakout.py",
                "--random-only",
                "--episodes",
                "1",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--seed is required", proc.stderr)


class VideoSelectionTests(unittest.TestCase):
    def test_median_selection_is_not_max(self):
        results = [
            {"episode": 1, "episode_reward": 1.0},
            {"episode": 2, "episode_reward": 2.0},
            {"episode": 3, "episode_reward": 10.0},
        ]
        selected = select_median_episode(results)
        self.assertEqual(selected["episode"], 2)
        self.assertEqual(selected["episode_reward"], 2.0)

    def test_median_selection_tie_prefers_smaller_episode(self):
        results = [
            {"episode": 1, "episode_reward": 1.0},
            {"episode": 2, "episode_reward": 3.0},
        ]
        selected = select_median_episode(results)
        self.assertEqual(selected["episode"], 1)

    def test_record_episode_collects_frames_and_reward(self):
        env = RenderableFakeEnv(
            [
                (
                    small_frame(10),
                    [
                        (small_frame(20), 1.0, False, False),
                        (small_frame(30), 2.0, True, False),
                    ],
                )
            ]
        )
        frames, result = record_episode(
            env,
            policy=lambda state: 0,
            seed=5,
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(len(frames), 3)  # initial + two steps
        self.assertEqual(result["episode_reward"], 3.0)
        self.assertEqual(result["episode_length"], 2)
        self.assertEqual(env.actions, [0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
