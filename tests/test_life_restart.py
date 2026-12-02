"""Tests for the life-loss-triggered environment restart evaluation."""

import unittest

import numpy as np

from src.dqn_atari.evaluation import (
    FIRE_ACTION,
    evaluate_policy_life_restart,
    get_ale_lives,
    make_random_policy_factory,
    median_selection_record,
    record_episode_life_restart,
)


def transition(
    value=0,
    reward=0.0,
    terminated=False,
    truncated=False,
    lives_after=5,
):
    """Build one scripted env transition."""
    return {
        "obs": np.full((2, 2), value, dtype=np.uint8),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "lives_after": int(lives_after),
    }


class FakeALE:
    def __init__(self, env):
        self.env = env

    def lives(self):
        return self.env.current_lives


class FakeLifeEnv:
    """Scripted env exposing ``unwrapped.ale.lives()``."""

    def __init__(self, initial_lives, transitions):
        self.initial_lives = int(initial_lives)
        self.transitions = list(transitions)
        self.current_lives = self.initial_lives
        self.step_idx = 0
        self.actions = []
        self.reset_seeds = []
        self.unwrapped = self
        self.ale = FakeALE(self)

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.step_idx = 0
        self.current_lives = self.initial_lives
        return np.zeros((2, 2), dtype=np.uint8), {}

    def step(self, action):
        self.actions.append(int(action))
        t = self.transitions[self.step_idx]
        self.step_idx += 1
        self.current_lives = int(t["lives_after"])
        return (
            t["obs"],
            t["reward"],
            t["terminated"],
            t["truncated"],
            {},
        )

    def close(self):
        pass


class RenderableLifeEnv(FakeLifeEnv):
    def render(self):
        return np.zeros((4, 4, 3), dtype=np.uint8)


def deterministic_factory(episode_index):
    return lambda state: 0


class RecordingPolicy:
    def __init__(self):
        self.states = []

    def factory(self, episode_index):
        def policy(state):
            self.states.append(np.asarray(state).copy())
            return 0

        return policy


class LifeRestartProtocolTests(unittest.TestCase):
    def test_initial_forced_fire_once(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, terminated=True, lives_after=5),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(env.actions, [FIRE_ACTION, 0])
        self.assertEqual(results[0]["initial_forced_fire"], 1)
        self.assertEqual(results[0]["forced_restart_count"], 0)
        self.assertEqual(results[0]["forced_fire_steps"], 1)
        self.assertEqual(results[0]["policy_steps"], 1)
        self.assertEqual(results[0]["episode_length"], 2)
        self.assertEqual(events, [])

    def test_no_extra_fire_without_life_loss(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=5),
                transition(value=3, lives_after=5, terminated=True),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(env.actions, [FIRE_ACTION, 0, 0])
        self.assertEqual(results[0]["life_loss_count"], 0)
        self.assertEqual(results[0]["forced_restart_count"], 0)
        self.assertEqual(events, [])

    def test_single_life_loss_triggers_one_fire(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4),
                transition(value=3, lives_after=4),
                transition(value=4, lives_after=4, terminated=True),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(env.actions, [FIRE_ACTION, 0, FIRE_ACTION, 0])
        self.assertEqual(results[0]["life_loss_count"], 1)
        self.assertEqual(results[0]["forced_restart_count"], 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["lives_before"], 5)
        self.assertEqual(events[0]["lives_after"], 4)
        self.assertEqual(events[0]["restart_action"], FIRE_ACTION)

    def test_two_consecutive_life_losses_trigger_two_fires(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4),
                transition(value=3, lives_after=4),
                transition(value=4, lives_after=3),
                transition(value=5, lives_after=3),
                transition(value=6, lives_after=3, terminated=True),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(
            env.actions,
            [FIRE_ACTION, 0, FIRE_ACTION, 0, FIRE_ACTION, 0],
        )
        self.assertEqual(results[0]["life_loss_count"], 2)
        self.assertEqual(results[0]["forced_restart_count"], 2)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["lives_before"], 5)
        self.assertEqual(events[1]["lives_before"], 4)

    def test_no_fire_after_terminated(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4, terminated=True),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(env.actions, [FIRE_ACTION, 0])
        self.assertEqual(results[0]["life_loss_count"], 1)
        self.assertEqual(results[0]["forced_restart_count"], 0)
        self.assertEqual(events, [])

    def test_no_fire_after_truncated(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4, truncated=True),
            ],
        )
        results, events = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(env.actions, [FIRE_ACTION, 0])
        self.assertEqual(results[0]["forced_restart_count"], 0)
        self.assertEqual(events, [])

    def test_forced_fire_observation_appended(self):
        recorder = RecordingPolicy()
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4),
                transition(value=3, lives_after=4),
                transition(value=4, lives_after=4, terminated=True),
            ],
        )
        evaluate_policy_life_restart(
            env, [0], recorder.factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        # After the forced FIRE (obs=3), the next policy state's last frame
        # must be the FIRE observation.
        self.assertTrue(
            np.array_equal(
                recorder.states[-1][-1],
                np.full((2, 2), 3, dtype=np.uint8),
            )
        )

    def test_normal_action_observation_not_lost_or_duplicated(self):
        recorder = RecordingPolicy()
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=5),
                transition(value=3, lives_after=4),
                transition(value=4, lives_after=4),
                transition(value=5, lives_after=4, terminated=True),
            ],
        )
        evaluate_policy_life_restart(
            env, [0], recorder.factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        expected = np.stack(
            [np.full((2, 2), v, dtype=np.uint8) for v in (1, 2, 3, 4)]
        )
        self.assertTrue(np.array_equal(recorder.states[-1], expected))

    def test_forced_fire_reward_and_steps_counted(self):
        env = FakeLifeEnv(
            5,
            [
                transition(value=1, reward=0.5, lives_after=5),
                transition(value=2, reward=1.0, lives_after=4),
                transition(value=3, reward=2.0, lives_after=4),
                transition(value=4, reward=3.0, lives_after=4, terminated=True),
            ],
        )
        results, _ = evaluate_policy_life_restart(
            env, [0], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        self.assertEqual(results[0]["episode_reward"], 6.5)
        self.assertEqual(results[0]["episode_length"], 4)
        self.assertEqual(results[0]["policy_steps"], 2)
        self.assertEqual(results[0]["forced_fire_steps"], 2)

    def test_dqn_and_random_share_seeds_and_restart_rules(self):
        def make_env():
            return FakeLifeEnv(
                5,
                [
                    transition(value=1, lives_after=5),
                    transition(value=2, lives_after=4),
                    transition(value=3, lives_after=4),
                    transition(value=4, lives_after=4, terminated=True),
                ],
            )

        dqn_env = make_env()
        dqn_results, dqn_events = evaluate_policy_life_restart(
            dqn_env, [1234], deterministic_factory, policy_name="dqn",
            stack_size=4, image_size=(2, 2),
        )
        random_env = make_env()
        random_results, random_events = evaluate_policy_life_restart(
            random_env,
            [1234],
            make_random_policy_factory(1234, 4),
            policy_name="random",
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(dqn_env.reset_seeds, [1234])
        self.assertEqual(random_env.reset_seeds, [1234])
        self.assertEqual(
            dqn_results[0]["forced_restart_count"],
            random_results[0]["forced_restart_count"],
        )
        self.assertEqual(len(dqn_events), len(random_events))
        self.assertEqual(dqn_events[0]["restart_action"], FIRE_ACTION)
        self.assertEqual(random_events[0]["restart_action"], FIRE_ACTION)

    def test_get_ale_lives_raises_when_unavailable(self):
        class NoLivesEnv:
            pass

        with self.assertRaises(RuntimeError):
            get_ale_lives(NoLivesEnv())

    def test_median_selection_rule_and_tie_break(self):
        rows = [
            {"episode": 1, "seed": 100, "episode_reward": 1.0,
             "episode_length": 10},
            {"episode": 2, "seed": 101, "episode_reward": 3.0,
             "episode_length": 20},
        ]
        rec = median_selection_record(rows)
        self.assertEqual(rec["median"], 2.0)
        self.assertEqual(rec["selected_episode"], 1)
        self.assertEqual(rec["seed"], 100)
        self.assertEqual(rec["absolute_deviation"], 1.0)

    def test_record_episode_life_restart_frames_and_stats(self):
        env = RenderableLifeEnv(
            5,
            [
                transition(value=1, lives_after=5),
                transition(value=2, lives_after=4),
                transition(value=3, lives_after=4),
                transition(value=4, lives_after=4, terminated=True),
            ],
        )
        frames, stats, events = record_episode_life_restart(
            env,
            deterministic_factory(0),
            seed=0,
            stack_size=4,
            image_size=(2, 2),
        )
        self.assertEqual(len(frames), stats["episode_length"] + 1)
        self.assertEqual(frames[0].shape, (4, 4, 3))
        self.assertEqual(stats["life_loss_count"], 1)
        self.assertEqual(stats["forced_restart_count"], 1)
        self.assertEqual(len(events), 1)

    def test_record_matches_evaluate_for_same_trajectory(self):
        transitions = [
            transition(value=1, lives_after=5),
            transition(value=2, lives_after=4),
            transition(value=3, lives_after=4),
            transition(value=4, lives_after=4, terminated=True),
        ]

        eval_env = FakeLifeEnv(5, transitions)
        results, events = evaluate_policy_life_restart(
            eval_env,
            [7],
            deterministic_factory,
            policy_name="dqn",
            stack_size=4,
            image_size=(2, 2),
        )
        record_env = RenderableLifeEnv(5, transitions)
        _, stats, record_events = record_episode_life_restart(
            record_env,
            deterministic_factory(0),
            seed=7,
            stack_size=4,
            image_size=(2, 2),
        )
        for key in stats:
            self.assertEqual(results[0][key], stats[key])
        self.assertEqual(
            events,
            [
                {"episode_id": 1, "seed": 7, "policy": "dqn", **event}
                for event in record_events
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
