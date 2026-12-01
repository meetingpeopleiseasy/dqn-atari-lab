"""Experience replay with frame-index storage.

Each transition is stored as a small record::

    (state_end_id, action, reward, next_state_end_id, terminated)

where ``state_end_id`` and ``next_state_end_id`` are the ids of the last frame
in the four-frame state and next-state stacks. Frames themselves are stored
once in a uint8 ring buffer, so overlapping four-frame windows do not create
redundant copies.

The public interface requires the caller (future training loop) to:

1. Call ``start_episode()`` before storing an episode's initial observation.
2. Store every real observation exactly once with ``add_frame()``.
3. Call ``push()`` once per environment step, after storing the step's
   resulting observation and before storing any observation from the next
   episode.

``push()`` associates the transition with the episode start recorded by the
most recent ``start_episode()``. The terminal/truncated observation is a real
observation and must be stored as the transition's ``next_state_end_id``.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-capacity experience replay with uint8 frame storage.

    Parameters
    ----------
    capacity:
        Maximum number of stored transitions.
    stack_size:
        Number of frames in a state stack (4 for DQN).
    frame_size:
        ``(height, width)`` of a preprocessed frame.
    seed:
        Optional seed for the sampling RNG.
    """

    def __init__(
        self,
        capacity: int,
        stack_size: int = 4,
        frame_size: Tuple[int, int] = (84, 84),
        seed: Optional[int] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")

        self.capacity = int(capacity)
        self.stack_size = int(stack_size)
        self.height, self.width = frame_size
        self._rng = random.Random(seed)

        # Audited bound under the actual call order (reset observation and each
        # step result are stored once, add_frame precedes push, and transitions
        # are evicted FIFO during push): live frames <= 2*capacity + stack_size
        # - 1, plus two frames written before the first push of a new episode.
        self._frame_capacity = 2 * self.capacity + self.stack_size + 1
        self._frame_buf = np.empty(
            (self._frame_capacity, self.height, self.width), dtype=np.uint8
        )
        self._frame_id_to_slot: Dict[int, int] = {}
        self._next_frame_id = 0
        self._current_episode_start_id: Optional[int] = None

        self._transitions: deque = deque(maxlen=self.capacity)

    def add_frame(self, frame: np.ndarray) -> int:
        """Store one uint8 ``(H, W)`` frame and return its id."""
        frame = np.asarray(frame, dtype=np.uint8)
        if frame.shape != (self.height, self.width):
            raise ValueError(
                f"Expected frame shape {(self.height, self.width)}, "
                f"got {frame.shape}."
            )

        frame_id = self._next_frame_id
        slot = frame_id % self._frame_capacity
        self._frame_buf[slot] = frame
        self._frame_id_to_slot[frame_id] = slot

        # Evict the frame that just fell out of the ring.
        self._frame_id_to_slot.pop(frame_id - self._frame_capacity, None)
        self._next_frame_id += 1
        return frame_id

    def start_episode(self) -> int:
        """Record the next frame id as the current episode's starting frame id.

        This must be called before storing the episode's initial observation
        and therefore before any ``push()`` for that episode.
        """
        self._current_episode_start_id = self._next_frame_id
        return self._current_episode_start_id

    def push(
        self,
        state_end_id: int,
        action: int,
        reward: float,
        next_state_end_id: int,
        terminated: bool,
    ) -> None:
        """Store one transition.

        ``terminated`` is the true episode-terminal flag. A Gymnasium
        ``truncated`` signal (time limit) must NOT be passed here; truncation
        is not a terminal state and should still bootstrap in the Bellman
        target. The caller keeps raw rewards separately and passes the clipped
        reward used for training if desired.

        The transition is associated with the episode start recorded by the
        most recent :meth:`start_episode` call. ``state_end_id`` and
        ``next_state_end_id`` must be live frame ids from that episode, and
        under the one-observation-per-step contract
        ``next_state_end_id == state_end_id + 1``.
        """
        if self._current_episode_start_id is None:
            raise RuntimeError(
                "start_episode() must be called before push()."
            )

        episode_start_id = self._current_episode_start_id
        state_end_id = int(state_end_id)
        next_state_end_id = int(next_state_end_id)

        if next_state_end_id != state_end_id + 1:
            raise ValueError(
                "next_state_end_id must equal state_end_id + 1; got "
                f"state_end_id={state_end_id}, "
                f"next_state_end_id={next_state_end_id}."
            )
        if state_end_id < episode_start_id:
            raise ValueError(
                f"state_end_id {state_end_id} precedes episode start "
                f"{episode_start_id}."
            )
        if next_state_end_id < episode_start_id:
            raise ValueError(
                f"next_state_end_id {next_state_end_id} precedes episode "
                f"start {episode_start_id}."
            )
        if state_end_id not in self._frame_id_to_slot:
            raise KeyError(
                f"state frame id {state_end_id} is not present in the buffer."
            )
        if next_state_end_id not in self._frame_id_to_slot:
            raise KeyError(
                f"next_state frame id {next_state_end_id} is not present "
                "in the buffer."
            )

        self._transitions.append(
            (
                state_end_id,
                int(action),
                float(reward),
                next_state_end_id,
                bool(terminated),
                episode_start_id,
            )
        )

    def _get_frame(self, frame_id: int) -> np.ndarray:
        try:
            slot = self._frame_id_to_slot[frame_id]
        except KeyError as exc:
            raise KeyError(
                f"Frame id {frame_id} has been evicted from the buffer."
            ) from exc
        return self._frame_buf[slot]

    def _get_stack(self, end_frame_id: int, episode_start_id: int) -> np.ndarray:
        """Reconstruct a stack, zero-padding ids earlier than the episode start.

        Frame ids at or after ``episode_start_id`` must still be present; a
        missing id there raises ``KeyError``. Ids before ``episode_start_id``
        are padded with zeros and are never read from a previous episode.
        """
        start = end_frame_id - self.stack_size + 1
        frames = []
        for frame_id in range(start, end_frame_id + 1):
            if frame_id < episode_start_id:
                frames.append(
                    np.zeros((self.height, self.width), dtype=np.uint8)
                )
            else:
                frames.append(self._get_frame(frame_id))
        return np.stack(frames, axis=0)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a uniform random minibatch as normalized float tensors.

        Returns a dict with keys ``states``, ``actions``, ``rewards``,
        ``next_states``, and ``terminated``. Image tensors are float32 in
        ``[0, 1]``; ``terminated`` is float32 ``0.0`` or ``1.0``.
        """
        if len(self._transitions) == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")

        batch_size = min(int(batch_size), len(self._transitions))
        indices = self._rng.sample(range(len(self._transitions)), batch_size)
        chosen = [self._transitions[i] for i in indices]

        states = np.empty(
            (batch_size, self.stack_size, self.height, self.width),
            dtype=np.uint8,
        )
        next_states = np.empty_like(states)
        actions = np.empty(batch_size, dtype=np.int64)
        rewards = np.empty(batch_size, dtype=np.float32)
        terminated = np.empty(batch_size, dtype=np.float32)

        for i, (s_end, action, reward, ns_end, done, ep_start) in enumerate(
            chosen
        ):
            states[i] = self._get_stack(s_end, ep_start)
            next_states[i] = self._get_stack(ns_end, ep_start)
            actions[i] = action
            rewards[i] = reward
            terminated[i] = 1.0 if done else 0.0

        return {
            "states": torch.from_numpy(states.astype(np.float32) / 255.0),
            "actions": torch.from_numpy(actions),
            "rewards": torch.from_numpy(rewards),
            "next_states": torch.from_numpy(next_states.astype(np.float32) / 255.0),
            "terminated": torch.from_numpy(terminated),
        }

    def __len__(self) -> int:
        return len(self._transitions)

    def state_dict(self) -> Dict[str, object]:
        """Return the complete replay state needed to resume sampling.

        This intentionally includes the frame ring, frame-id mapping,
        transition queue, episode metadata, counters, and sampling RNG state.
        It is not a weights checkpoint.
        """
        return {
            "capacity": self.capacity,
            "stack_size": self.stack_size,
            "height": self.height,
            "width": self.width,
            "frame_buf": self._frame_buf.copy(),
            "frame_id_to_slot": dict(self._frame_id_to_slot),
            "next_frame_id": self._next_frame_id,
            "current_episode_start_id": self._current_episode_start_id,
            "transitions": list(self._transitions),
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """Restore a state produced by :meth:`state_dict`."""
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity does not match checkpoint.")
        if state["stack_size"] != self.stack_size:
            raise ValueError("Replay stack size does not match checkpoint.")
        if (state["height"], state["width"]) != (self.height, self.width):
            raise ValueError("Replay frame size does not match checkpoint.")

        self._frame_buf = np.array(state["frame_buf"], dtype=np.uint8).copy()
        self._frame_id_to_slot = {
            int(k): int(v) for k, v in state["frame_id_to_slot"].items()
        }
        self._next_frame_id = int(state["next_frame_id"])
        self._current_episode_start_id = state["current_episode_start_id"]
        self._transitions = deque(
            [tuple(t) for t in state["transitions"]], maxlen=self.capacity
        )
        self._rng.setstate(state["rng_state"])


if __name__ == "__main__":  # pragma: no cover - lightweight manual check
    buffer = ReplayBuffer(capacity=8, stack_size=4, frame_size=(84, 84), seed=0)
    buffer.start_episode()
    frame = np.zeros((84, 84), dtype=np.uint8)
    ids = [buffer.add_frame(frame) for _ in range(6)]
    buffer.push(ids[3], 1, 1.0, ids[4], False)
    buffer.push(ids[4], 2, 0.0, ids[5], True)
    batch = buffer.sample(2)
    print("buffer length:", len(buffer))
    print("states shape:", tuple(batch["states"].shape))
    print("terminated:", batch["terminated"])
