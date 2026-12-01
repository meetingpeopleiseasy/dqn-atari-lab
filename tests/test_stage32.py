"""Tests for Stage 3.2 instrumentation and checkpointing."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.checkpoint import (
    final_checkpoint_name,
    load_resume_checkpoint,
    load_weights_checkpoint,
    load_weights_into_agent,
    save_resume_checkpoint,
    save_weights_checkpoint,
)
from src.dqn_atari.completion import finalize_training
from src.dqn_atari.instrumentation import Recorder, create_experiment_dir
from src.dqn_atari.replay_buffer import ReplayBuffer
from src.dqn_atari.train import linear_epsilon, train_breakout
from tests.test_train_loop import FakeAgent, FakeEnv, frame, make_config


class MetricFakeAgent(FakeAgent):
    def __init__(self, actions=None):
        super().__init__(actions)
        self.lr = 0.001

    @property
    def learning_rate(self):
        return self.lr

    def optimize_with_stats(self, batch):
        self.optimize_calls += 1
        return 0.5, 1.25


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class MetricsTests(unittest.TestCase):
    def test_metrics_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, run_id = create_experiment_dir(tmp, "run_metrics")
            env = FakeEnv(
                [
                    (
                        frame(0),
                        [
                            (frame(10 + i), float(i + 1), False, i == 3)
                            for i in range(4)
                        ],
                    )
                ]
            )
            buffer = ReplayBuffer(
                capacity=16, stack_size=4, frame_size=(2, 2), seed=0
            )
            agent = MetricFakeAgent()
            config = make_config(
                learning_starts=3,
                batch_size=2,
                log_interval=2,
                rolling_window=3,
                target_update_interval=4,
            )
            recorder = Recorder(run_dir, run_id, config, {"seed": 0})

            metrics = train_breakout(
                env,
                agent,
                buffer,
                config,
                max_env_steps=4,
                recorder=recorder,
                log_interval=2,
                rolling_window=3,
                progress_every=None,
            )
            recorder.close()

            episodes = read_csv(run_dir / "episode_log.csv")
            self.assertEqual(len(episodes), 1)
            self.assertEqual(float(episodes[0]["episode_reward"]), 10.0)
            self.assertEqual(int(episodes[0]["episode_length"]), 4)
            self.assertEqual(float(episodes[0]["rolling_mean_reward"]), 10.0)
            self.assertEqual(
                float(episodes[0]["epsilon"]),
                linear_epsilon(3, config["epsilon_start"],
                               config["epsilon_end"],
                               config["epsilon_decay_steps"]),
            )

            steps = read_csv(run_dir / "training_log.csv")
            self.assertEqual([int(r["global_step"]) for r in steps], [2, 4])
            # Step 2 is before warm-up: no optimizer update has happened.
            self.assertEqual(steps[0]["last_loss"], "")
            self.assertEqual(steps[0]["last_q_value"], "")
            self.assertEqual(steps[0]["optimization_steps"], "0")
            # Step 4 has seen two optimizer updates and one target update.
            self.assertEqual(float(steps[1]["last_loss"]), 0.5)
            self.assertEqual(float(steps[1]["last_q_value"]), 1.25)
            self.assertEqual(float(steps[1]["learning_rate"]), 0.001)
            self.assertEqual(steps[1]["optimization_steps"], "2")
            self.assertEqual(steps[1]["target_updates"], "1")
            self.assertEqual(metrics["optimization_steps"], 2)
            self.assertEqual(metrics["target_updates"], 1)


class PersistenceTests(unittest.TestCase):
    def test_existing_run_dir_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            create_experiment_dir(tmp, "fixed_id")
            with self.assertRaises(FileExistsError):
                create_experiment_dir(tmp, "fixed_id")

    def test_config_snapshot_is_resolved_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, run_id = create_experiment_dir(tmp, "run_config")
            config = make_config(learning_starts=99, batch_size=7)
            recorder = Recorder(run_dir, run_id, config, {})
            recorder.close()
            saved = json.loads((run_dir / "config.json").read_text())
            self.assertEqual(saved["learning_starts"], 99)
            self.assertEqual(saved["batch_size"], 7)


class CheckpointTests(unittest.TestCase):
    def test_weights_checkpoint_loads_and_keeps_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            agent = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            x = torch.rand(2, 4, 84, 84)
            before = agent.online(x)
            save_weights_checkpoint(path, agent, 42, {"env_id": "ALE/Breakout-v5"})

            payload = load_weights_checkpoint(path)
            self.assertEqual(payload["type"], "weights")
            self.assertEqual(payload["global_step"], 42)

            other = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            load_weights_into_agent(other, payload)
            self.assertTrue(torch.equal(before, other.online(x)))

    def test_resume_checkpoint_roundtrip_counters_and_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            agent = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            counters = {
                "global_step": 123,
                "optimization_steps": 7,
                "target_updates": 2,
                "episode_count": 5,
                "recent_rewards": [1.0, 2.0],
            }
            rng = {
                "python": __import__("random").getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            }
            save_resume_checkpoint(
                path, agent, counters, rng, {"env_id": "test"},
                include_replay=False,
            )

            payload = load_resume_checkpoint(path)
            self.assertEqual(payload["type"], "training_resume")
            self.assertFalse(payload["replay_included"])
            self.assertEqual(payload["counters"], counters)

            other = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            load_weights_into_agent(other, payload)
            other.optimizer.load_state_dict(payload["optimizer_state"])
            self.assertEqual(
                other.optimizer.param_groups[0]["lr"],
                agent.optimizer.param_groups[0]["lr"],
            )

    def test_replay_buffer_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf1 = ReplayBuffer(
                capacity=8, stack_size=4, frame_size=(1, 1), seed=0
            )
            buf1.start_episode()
            ids = [
                buf1.add_frame(np.full((1, 1), v, dtype=np.uint8))
                for v in range(6)
            ]
            buf1.push(ids[3], 1, 1.0, ids[4], False)
            buf1.push(ids[4], 2, 0.0, ids[5], True)
            state = buf1.state_dict()

            buf2 = ReplayBuffer(
                capacity=8, stack_size=4, frame_size=(1, 1), seed=0
            )
            buf2.load_state_dict(state)
            batch2 = buf2.sample(2)

            buf3 = ReplayBuffer(
                capacity=8, stack_size=4, frame_size=(1, 1), seed=0
            )
            buf3.load_state_dict(state)
            batch3 = buf3.sample(2)

            for key in batch2:
                self.assertTrue(torch.equal(batch2[key], batch3[key]))

    def test_weights_are_not_treated_as_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            agent = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            save_weights_checkpoint(path, agent, 0, {})
            with self.assertRaises(ValueError):
                load_resume_checkpoint(path)

    def test_weights_checkpoint_records_episode_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights_final.pt"
            agent = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            save_weights_checkpoint(
                path, agent, 500000, {"env_id": "ALE/Breakout-v5"},
                episode_count=1234,
            )
            payload = load_weights_checkpoint(path)
            self.assertEqual(payload["global_step"], 500000)
            self.assertEqual(payload["episode_count"], 1234)

    def test_final_checkpoint_name_complete_and_incomplete(self):
        self.assertEqual(
            final_checkpoint_name(500000, 500000),
            "weights_final_step_500000.pt",
        )
        self.assertEqual(
            final_checkpoint_name(499999, 500000),
            "weights_final_step_499999_incomplete.pt",
        )

    def test_checkpoint_save_failure_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp) / "blocked"
            blocked.write_text("not a directory")
            agent = DQNAgent(
                num_actions=4, in_channels=4, learning_rate=1e-4, device="cpu"
            )
            with self.assertRaises((FileExistsError, OSError)):
                save_weights_checkpoint(
                    blocked / "weights.pt", agent, 0, {}
                )


class FinalCheckpointIntegrationTests(unittest.TestCase):
    class Fake84Env:
        def __init__(self):
            self.actions = []

        def reset(self, seed=None):
            return np.zeros((84, 84), dtype=np.uint8), {}

        def step(self, action):
            self.actions.append(action)
            return (
                np.zeros((84, 84), dtype=np.uint8),
                0.0,
                False,
                False,
                {},
            )

        def close(self):
            pass

    def test_final_checkpoint_persists_and_loads(self):
        import time

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, run_id = create_experiment_dir(tmp, "run_integration")
            config = {
                "frame_stack_size": 4,
                "image_size": [84, 84],
                "batch_size": 32,
                "learning_starts": 100,
                "epsilon_start": 1.0,
                "epsilon_end": 0.1,
                "epsilon_decay_steps": 100,
                "target_update_interval": 100,
                "reward_clipping": True,
                "rolling_window": 100,
                "checkpoint_interval": 2,
                "learning_rate": 0.0001,
                "gamma": 0.99,
                "max_grad_norm": 10.0,
            }
            recorder = Recorder(run_dir, run_id, config, {"seed": 0})
            agent = DQNAgent(
                num_actions=4,
                in_channels=4,
                learning_rate=1e-4,
                gamma=0.99,
                device="cpu",
                max_grad_norm=10.0,
            )
            buffer = ReplayBuffer(
                capacity=16, stack_size=4, frame_size=(84, 84), seed=0
            )
            env = self.Fake84Env()

            metrics = train_breakout(
                env,
                agent,
                buffer,
                config,
                max_env_steps=7,
                seed=0,
                progress_every=None,
                recorder=recorder,
                log_interval=100,
                rolling_window=100,
            )

            summary = finalize_training(
                run_dir=run_dir,
                run_id=run_id,
                agent=agent,
                config=config,
                metrics=metrics,
                target_global_step=7,
                recorder=recorder,
                start_time=time.time(),
                seed=0,
            )
            recorder.close()

            final_path = run_dir / "checkpoints" / "weights_final_step_7.pt"
            self.assertTrue(final_path.exists())
            payload = load_weights_checkpoint(final_path)
            self.assertEqual(payload["global_step"], 7)
            self.assertEqual(payload["episode_count"], 1)
            self.assertEqual(summary["global_step"], 7)
            self.assertEqual(summary["episode_count"], 1)
            self.assertEqual(summary["completion_status"], "completed")
            self.assertEqual(summary["final_checkpoint"], str(final_path))

    def test_final_checkpoint_failure_writes_no_summary(self):
        import time

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, run_id = create_experiment_dir(tmp, "run_failure")
            config = {
                "frame_stack_size": 4,
                "image_size": [84, 84],
                "batch_size": 32,
                "learning_starts": 100,
                "epsilon_start": 1.0,
                "epsilon_end": 0.1,
                "epsilon_decay_steps": 100,
                "target_update_interval": 100,
                "reward_clipping": True,
                "rolling_window": 100,
                "checkpoint_interval": 2,
            }
            recorder = Recorder(run_dir, run_id, config, {"seed": 0})
            agent = DQNAgent(
                num_actions=4,
                in_channels=4,
                learning_rate=1e-4,
                device="cpu",
            )
            metrics = {
                "global_step": 7,
                "optimization_steps": 0,
                "target_updates": 0,
                "episode_count": 1,
                "episode_rewards": [0.0],
            }
            (run_dir / "checkpoints").write_text("blocked")

            with self.assertRaises((FileExistsError, OSError)):
                finalize_training(
                    run_dir=run_dir,
                    run_id=run_id,
                    agent=agent,
                    config=config,
                    metrics=metrics,
                    target_global_step=7,
                    recorder=recorder,
                    start_time=time.time(),
                    seed=0,
                )
            self.assertFalse((run_dir / "summary.json").exists())
            recorder.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
