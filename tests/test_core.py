"""Fast CPU tests for the DQN core components.

Run from the project root with:

    source .venv/bin/activate
    python -m unittest tests.test_core -v
"""

import copy
import unittest

import numpy as np
import torch

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.network import DQN
from src.dqn_atari.preprocessing import (
    FrameStack,
    preprocess_frame,
    resize_grayscale,
    rgb_to_grayscale,
)
from src.dqn_atari.replay_buffer import ReplayBuffer


def make_rgb_frame(height=210, width=160):
    """Create a deterministic, non-uniform RGB test frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = np.arange(width, dtype=np.uint8).reshape(1, -1)
    frame[..., 1] = np.arange(height, dtype=np.uint8).reshape(-1, 1)
    frame[..., 2] = 40
    return frame


class PreprocessingTests(unittest.TestCase):
    def test_rgb_to_grayscale(self):
        frame = np.zeros((4, 5, 3), dtype=np.uint8)
        frame[..., 0] = 255
        gray = rgb_to_grayscale(frame)
        self.assertEqual(gray.shape, (4, 5))
        self.assertEqual(gray.dtype, np.uint8)
        self.assertTrue(np.all(gray == 76))  # round(255 * 0.299) = 76

    def test_resize_to_84(self):
        frame = make_rgb_frame()
        gray = rgb_to_grayscale(frame)
        resized = resize_grayscale(gray, (84, 84))
        self.assertEqual(resized.shape, (84, 84))
        self.assertEqual(resized.dtype, np.uint8)

    def test_preprocess_shape_and_dtype(self):
        frame = make_rgb_frame()
        processed = preprocess_frame(frame)
        self.assertEqual(processed.shape, (84, 84))
        self.assertEqual(processed.dtype, np.uint8)

    def test_frame_stack_shape(self):
        stack = FrameStack(stack_size=4, frame_size=(84, 84))
        for _ in range(4):
            stack.append(make_rgb_frame())
        self.assertEqual(stack.state.shape, (4, 84, 84))
        self.assertEqual(stack.state.dtype, np.uint8)

    def test_stack_reset(self):
        stack = FrameStack(stack_size=4, frame_size=(84, 84))
        stack.append(make_rgb_frame())
        stack.append(make_rgb_frame())
        stack.reset()
        self.assertTrue(np.all(stack.state == 0))


class ReplayBufferTests(unittest.TestCase):
    def test_insertion_and_sampling(self):
        buffer = ReplayBuffer(capacity=4, stack_size=4, frame_size=(84, 84), seed=0)
        buffer.start_episode()
        frame = np.zeros((84, 84), dtype=np.uint8)
        ids = [buffer.add_frame(frame) for _ in range(8)]

        buffer.push(ids[3], 1, 1.0, ids[4], False)
        buffer.push(ids[4], 2, 0.0, ids[5], True)
        self.assertEqual(len(buffer), 2)

        batch = buffer.sample(2)
        self.assertEqual(batch["states"].shape, (2, 4, 84, 84))
        self.assertEqual(batch["actions"].shape, (2,))
        self.assertIn("terminated", batch)

    def test_batch_tensor_dimensions_and_normalization(self):
        buffer = ReplayBuffer(capacity=16, stack_size=4, frame_size=(84, 84), seed=1)
        buffer.start_episode()
        frame = np.full((84, 84), 255, dtype=np.uint8)
        ids = [buffer.add_frame(frame) for _ in range(6)]
        buffer.push(ids[3], 0, 1.0, ids[4], False)
        buffer.push(ids[4], 3, 0.0, ids[5], True)

        batch = buffer.sample(2)
        self.assertEqual(batch["states"].dtype, torch.float32)
        self.assertEqual(batch["actions"].dtype, torch.int64)
        self.assertEqual(batch["rewards"].dtype, torch.float32)
        self.assertEqual(batch["terminated"].dtype, torch.float32)
        self.assertGreaterEqual(batch["states"].min().item(), 0.0)
        self.assertLessEqual(batch["states"].max().item(), 1.0)


class NetworkTests(unittest.TestCase):
    def test_cnn_io_dimensions(self):
        model = DQN(in_channels=4, num_actions=4)
        x = torch.zeros((2, 4, 84, 84), dtype=torch.float32)
        with torch.no_grad():
            y = model(x)
        self.assertEqual(tuple(y.shape), (2, 4))


class AgentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        np.random.seed(0)
        self.agent = DQNAgent(
            num_actions=4,
            in_channels=4,
            learning_rate=1e-4,
            gamma=0.99,
            device="cpu",
            max_grad_norm=10.0,
        )
        self.state = np.zeros((4, 84, 84), dtype=np.uint8)

    def test_action_selection(self):
        action = self.agent.select_action(self.state, epsilon=0.0)
        self.assertIsInstance(action, int)
        self.assertIn(action, range(4))

        random_actions = {
            self.agent.select_action(self.state, epsilon=1.0) for _ in range(200)
        }
        self.assertGreaterEqual(len(random_actions), 1)

    def test_one_optimizer_update(self):
        buffer = ReplayBuffer(capacity=4, stack_size=4, frame_size=(84, 84), seed=0)
        buffer.start_episode()
        frame = np.zeros((84, 84), dtype=np.uint8)
        ids = [buffer.add_frame(frame) for _ in range(6)]
        buffer.push(ids[3], 1, 1.0, ids[4], False)
        buffer.push(ids[4], 2, 0.0, ids[5], True)
        batch = buffer.sample(2)

        loss = self.agent.optimize(batch)
        self.assertTrue(np.isfinite(loss))

    def test_target_not_updated_by_backprop(self):
        buffer = ReplayBuffer(capacity=4, stack_size=4, frame_size=(84, 84), seed=0)
        buffer.start_episode()
        frame = np.zeros((84, 84), dtype=np.uint8)
        ids = [buffer.add_frame(frame) for _ in range(6)]
        buffer.push(ids[3], 1, 1.0, ids[4], False)
        buffer.push(ids[4], 2, 0.0, ids[5], True)
        batch = buffer.sample(2)

        before = {
            name: param.detach().clone()
            for name, param in self.agent.target.named_parameters()
        }
        self.agent.optimize(batch)

        for name, param in self.agent.target.named_parameters():
            self.assertTrue(
                torch.equal(param.detach(), before[name]),
                f"target parameter {name} changed during an optimizer step.",
            )


class FrameStackEpisodeResetTests(unittest.TestCase):
    def test_reset_zero_fills_and_does_not_reuse_old_frames(self):
        stack = FrameStack(stack_size=4, frame_size=(1, 1))
        for value in (10, 20, 30, 40):
            stack.append(np.full((1, 1), value, dtype=np.uint8))

        # Before reset the history must be the four previous frames.
        np.testing.assert_array_equal(
            stack.state.reshape(-1), np.array([10, 20, 30, 40], dtype=np.uint8)
        )

        stack.reset()
        np.testing.assert_array_equal(
            stack.state.reshape(-1), np.array([0, 0, 0, 0], dtype=np.uint8)
        )

        # The first frame of the new episode joins three zero slots; none of
        # the old episode's frames may remain.
        stack.append(np.full((1, 1), 50, dtype=np.uint8))
        np.testing.assert_array_equal(
            stack.state.reshape(-1), np.array([0, 0, 0, 50], dtype=np.uint8)
        )


class ReplayBufferFrameReconstructionTests(unittest.TestCase):
    def _stack_values(self, batch, key, index):
        return (batch[key][index].numpy() * 255).astype(np.int64).reshape(-1)

    def test_consecutive_states_reconstruct_correctly(self):
        buffer = ReplayBuffer(
            capacity=8, stack_size=4, frame_size=(1, 1), seed=0
        )
        buffer.start_episode()
        ids = []
        for value in (10, 20, 30, 40, 50):
            ids.append(
                buffer.add_frame(np.full((1, 1), value, dtype=np.uint8))
            )

        # state ends at frame id 3 -> [10, 20, 30, 40]
        # next_state ends at frame id 4 -> [20, 30, 40, 50]
        buffer.push(ids[3], action=1, reward=1.0, next_state_end_id=ids[4],
                    terminated=False)

        batch = buffer.sample(1)
        state = self._stack_values(batch, "states", 0)
        next_state = self._stack_values(batch, "next_states", 0)

        np.testing.assert_array_equal(state, np.array([10, 20, 30, 40]))
        np.testing.assert_array_equal(next_state, np.array([20, 30, 40, 50]))

    def test_episode_start_zero_padding(self):
        buffer = ReplayBuffer(
            capacity=4, stack_size=4, frame_size=(1, 1), seed=0
        )
        start = buffer.start_episode()
        id0 = buffer.add_frame(np.full((1, 1), 10, dtype=np.uint8))
        id1 = buffer.add_frame(np.full((1, 1), 20, dtype=np.uint8))
        buffer.push(id0, 0, 0.0, id1, False)

        batch = buffer.sample(1)
        np.testing.assert_array_equal(
            self._stack_values(batch, "states", 0),
            np.array([0, 0, 0, 10]),
        )
        np.testing.assert_array_equal(
            self._stack_values(batch, "next_states", 0),
            np.array([0, 0, 10, 20]),
        )

    def test_no_cross_episode_reconstruction(self):
        buffer = ReplayBuffer(
            capacity=16, stack_size=4, frame_size=(1, 1), seed=0
        )
        set1 = {10, 20, 30, 40, 50}
        set2 = {60, 70, 80, 90, 100}

        buffer.start_episode()
        ids1 = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in sorted(set1)
        ]
        for t in range(len(ids1) - 1):
            buffer.push(ids1[t], 0, 0.0, ids1[t + 1], False)

        buffer.start_episode()
        ids2 = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in sorted(set2)
        ]
        for t in range(len(ids2) - 1):
            buffer.push(ids2[t], 0, 0.0, ids2[t + 1], False)

        for (s_end, _, _, ns_end, _, ep_start) in buffer._transitions:
            for end in (s_end, ns_end):
                stack = buffer._get_stack(end, ep_start).reshape(-1)
                nonzero = {int(v) for v in stack if int(v) != 0}
                self.assertTrue(nonzero <= set1 or nonzero <= set2)
                self.assertFalse(nonzero & set1 and nonzero & set2)

    def test_invalid_frame_id_rejected_by_push(self):
        buffer = ReplayBuffer(
            capacity=4, stack_size=4, frame_size=(1, 1), seed=0
        )
        buffer.start_episode()
        buffer.add_frame(np.full((1, 1), 1, dtype=np.uint8))
        buffer.add_frame(np.full((1, 1), 2, dtype=np.uint8))
        with self.assertRaises(KeyError):
            buffer.push(99, 0, 0.0, 100, False)

    def test_invalid_episode_start_rejected_by_push(self):
        buffer = ReplayBuffer(
            capacity=4, stack_size=4, frame_size=(1, 1), seed=0
        )
        with self.assertRaises(RuntimeError):
            buffer.push(0, 0, 0.0, 1, False)

        buffer.start_episode()
        ids = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(5)
        ]
        # New episode start; ids[1]/ids[2] are from the previous episode.
        buffer.start_episode()
        with self.assertRaises(ValueError):
            buffer.push(ids[1], 0, 0.0, ids[2], False)

    def test_non_consecutive_ids_rejected(self):
        buffer = ReplayBuffer(
            capacity=4, stack_size=4, frame_size=(1, 1), seed=0
        )
        buffer.start_episode()
        ids = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(3)
        ]
        with self.assertRaises(ValueError):
            buffer.push(ids[0], 0, 0.0, ids[2], False)

    def test_stale_earliest_history_raises(self):
        buffer = ReplayBuffer(
            capacity=2, stack_size=4, frame_size=(1, 1), seed=0
        )
        buffer.start_episode()
        ids = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(6)
        ]
        buffer.push(ids[0], 0, 0.0, ids[1], False)

        while ids[0] in buffer._frame_id_to_slot:
            buffer.add_frame(np.full((1, 1), 255, dtype=np.uint8))
        with self.assertRaises(KeyError):
            buffer.sample(1)

    def test_stale_next_state_raises(self):
        buffer = ReplayBuffer(
            capacity=2, stack_size=4, frame_size=(1, 1), seed=0
        )
        buffer.start_episode()
        ids = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(6)
        ]
        buffer.push(ids[3], 0, 0.0, ids[4], False)

        while ids[4] in buffer._frame_id_to_slot:
            buffer.add_frame(np.full((1, 1), 255, dtype=np.uint8))
        self.assertNotIn(ids[4], buffer._frame_id_to_slot)
        with self.assertRaises(KeyError):
            buffer._get_frame(ids[4])

    def test_worst_case_capacity_construction(self):
        buffer = ReplayBuffer(
            capacity=2, stack_size=4, frame_size=(1, 1), seed=0
        )
        self.assertEqual(buffer._frame_capacity, 2 * 2 + 4 + 1)

        # Episode A: length k=4, frames 0..4.
        buffer.start_episode()
        ids_a = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(5)
        ]
        for t in range(4):
            buffer.push(ids_a[t], 0, 0.0, ids_a[t + 1], False)

        # N-1 subsequent one-step episodes.
        buffer.start_episode()
        id_b0 = buffer.add_frame(np.full((1, 1), 5, dtype=np.uint8))
        id_b1 = buffer.add_frame(np.full((1, 1), 6, dtype=np.uint8))
        buffer.push(id_b0, 0, 0.0, id_b1, False)

        # Deque now holds t3 (episode A) and B0.
        self.assertEqual(len(buffer), 2)
        expected = {
            (ids_a[3], 0): ([0, 1, 2, 3], [1, 2, 3, 4]),
            (id_b0, id_b0): ([0, 0, 0, 5], [0, 0, 5, 6]),
        }
        for (s_end, _, _, ns_end, _, ep_start) in buffer._transitions:
            exp_state, exp_next = expected[(s_end, ep_start)]
            np.testing.assert_array_equal(
                buffer._get_stack(s_end, ep_start).reshape(-1),
                np.array(exp_state, dtype=np.uint8),
            )
            np.testing.assert_array_equal(
                buffer._get_stack(ns_end, ep_start).reshape(-1),
                np.array(exp_next, dtype=np.uint8),
            )

    def test_full_reset_lifecycle_no_overwrite(self):
        buffer = ReplayBuffer(
            capacity=2, stack_size=4, frame_size=(1, 1), seed=0
        )
        # Build the worst-case retained set: t3 of episode A + B0.
        buffer.start_episode()
        ids_a = [
            buffer.add_frame(np.full((1, 1), v, dtype=np.uint8))
            for v in range(5)
        ]
        for t in range(4):
            buffer.push(ids_a[t], 0, 0.0, ids_a[t + 1], False)
        buffer.start_episode()
        id_b0 = buffer.add_frame(np.full((1, 1), 5, dtype=np.uint8))
        id_b1 = buffer.add_frame(np.full((1, 1), 6, dtype=np.uint8))
        buffer.push(id_b0, 0, 0.0, id_b1, False)

        # New episode: reset observation, first result observation, then push.
        buffer.start_episode()
        id_c0 = buffer.add_frame(np.full((1, 1), 7, dtype=np.uint8))
        id_c1 = buffer.add_frame(np.full((1, 1), 8, dtype=np.uint8))
        buffer.push(id_c0, 0, 0.0, id_c1, False)

        expected = {
            (id_b0, id_b0): ([0, 0, 0, 5], [0, 0, 5, 6]),
            (id_c0, id_c0): ([0, 0, 0, 7], [0, 0, 7, 8]),
        }
        for (s_end, _, _, ns_end, _, ep_start) in buffer._transitions:
            exp_state, exp_next = expected[(s_end, ep_start)]
            np.testing.assert_array_equal(
                buffer._get_stack(s_end, ep_start).reshape(-1),
                np.array(exp_state, dtype=np.uint8),
            )
            np.testing.assert_array_equal(
                buffer._get_stack(ns_end, ep_start).reshape(-1),
                np.array(exp_next, dtype=np.uint8),
            )

    def test_multiple_wrap_arounds_reconstruct_values(self):
        buffer = ReplayBuffer(
            capacity=4, stack_size=4, frame_size=(1, 1), seed=0
        )
        lengths = [3, 1, 5, 2, 4, 1, 2]
        values = {}
        value = 0

        for length in lengths:
            start = buffer.start_episode()
            reset_id = buffer.add_frame(
                np.full((1, 1), value, dtype=np.uint8)
            )
            values[reset_id] = value
            value += 1
            prev_id = reset_id
            for _ in range(length):
                step_id = buffer.add_frame(
                    np.full((1, 1), value, dtype=np.uint8)
                )
                values[step_id] = value
                value += 1
                buffer.push(prev_id, 0, 0.0, step_id, False)
                prev_id = step_id

        for (s_end, _, _, ns_end, _, ep_start) in buffer._transitions:
            for end in (s_end, ns_end):
                stack = buffer._get_stack(end, ep_start).reshape(-1)
                expected = []
                for fid in range(end - 3, end + 1):
                    if fid < ep_start:
                        expected.append(0)
                    else:
                        self.assertIn(fid, values)
                        expected.append(values[fid])
                np.testing.assert_array_equal(
                    stack, np.array(expected, dtype=np.uint8)
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
