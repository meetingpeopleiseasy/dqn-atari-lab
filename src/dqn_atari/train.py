"""DQN training loop for the Atari lab."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Dict, Optional

import numpy as np

from .preprocessing import FrameStack


def linear_epsilon(
    step: int, start: float, end: float, decay_steps: int
) -> float:
    """Return epsilon for ``step`` with linear decay from ``start`` to ``end``.

    At step 0 the value is ``start``. At and after ``decay_steps`` it is
    ``end``. If ``decay_steps <= 0`` the schedule is constant ``end``.
    """
    step = int(step)
    decay_steps = int(decay_steps)
    if decay_steps <= 0:
        return float(end)
    progress = min(1.0, step / decay_steps)
    return float(start) + (float(end) - float(start)) * progress


def train_breakout(
    env: Any,
    agent: Any,
    buffer: Any,
    config: Dict[str, Any],
    max_env_steps: int,
    seed: Optional[int] = None,
    progress_every: Optional[int] = 1000,
    recorder: Any = None,
    log_interval: Optional[int] = None,
    rolling_window: Optional[int] = None,
    on_episode_end: Optional[Callable[[Dict[str, Any]], None]] = None,
    initial_global_step: int = 0,
    initial_optimization_steps: int = 0,
    initial_target_updates: int = 0,
    initial_episode_count: int = 0,
    initial_recent_rewards: tuple[float, ...] = (),
) -> Dict[str, Any]:
    """Run the core DQN interaction/optimization loop.

    ``max_env_steps`` is an absolute global-step target. On resume, pass the
    resumed ``initial_global_step`` and a target greater than it.

    Instrumentation is optional: when ``recorder`` is provided, episode and
    training-step rows are written incrementally. ``on_episode_end`` is called
    after each episode is recorded, which is the safe episode-boundary point
    for checkpointing.
    """
    stack_size = int(config["frame_stack_size"])
    image_size = tuple(config["image_size"])
    batch_size = int(config["batch_size"])
    learning_starts = int(config["learning_starts"])
    target_update_interval = int(config["target_update_interval"])
    reward_clipping = bool(config.get("reward_clipping", True))

    epsilon_start = float(config["epsilon_start"])
    epsilon_end = float(config["epsilon_end"])
    epsilon_decay_steps = int(config["epsilon_decay_steps"])

    if rolling_window is None:
        rolling_window = int(config.get("rolling_window", 100))

    stack = FrameStack(stack_size=stack_size, frame_size=image_size)

    global_step = int(initial_global_step)
    optimization_steps = int(initial_optimization_steps)
    target_updates = int(initial_target_updates)
    episode_number = int(initial_episode_count) + 1

    recent_rewards: deque[float] = deque(maxlen=rolling_window)
    for reward in initial_recent_rewards:
        recent_rewards.append(float(reward))

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    losses: list[float] = []
    target_update_steps: list[int] = []

    last_loss: Optional[float] = None
    last_q_value: Optional[float] = None
    last_epsilon: float = epsilon_start

    while global_step < max_env_steps:
        if global_step == 0 and seed is not None:
            obs, info = env.reset(seed=seed)
        else:
            obs, info = env.reset()

        # Start a fresh episode boundary before the initial observation is
        # stored. The reset observation is stored exactly once below.
        buffer.start_episode()
        stack.reset()
        stack.append(obs)
        state = stack.state
        state_end_id = buffer.add_frame(state[-1])

        episode_reward = 0.0
        episode_length = 0
        terminated = False
        truncated = False

        while True:
            # global_step has not yet been incremented for this action, so the
            # first action uses linear_epsilon(initial_global_step, ...).
            epsilon = linear_epsilon(
                global_step,
                epsilon_start,
                epsilon_end,
                epsilon_decay_steps,
            )
            last_epsilon = epsilon
            action = agent.select_action(state, epsilon)

            next_obs, reward, terminated, truncated, info = env.step(action)
            global_step += 1
            episode_reward += float(reward)
            episode_length += 1

            # Store the step result observation before pushing. The final
            # observation before reset is this step's next_obs.
            stack.append(next_obs)
            state = stack.state
            next_state_end_id = buffer.add_frame(state[-1])

            clipped_reward = (
                float(np.sign(reward)) if reward_clipping else float(reward)
            )
            buffer.push(
                state_end_id,
                int(action),
                clipped_reward,
                next_state_end_id,
                bool(terminated),
            )
            state_end_id = next_state_end_id

            if len(buffer) >= learning_starts and len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                if hasattr(agent, "optimize_with_stats"):
                    loss, q_value = agent.optimize_with_stats(batch)
                    last_loss = float(loss)
                    last_q_value = float(q_value)
                else:
                    last_loss = float(agent.optimize(batch))
                    last_q_value = None
                losses.append(last_loss)
                optimization_steps += 1

                if (
                    global_step > 0
                    and global_step % target_update_interval == 0
                ):
                    agent.update_target()
                    target_updates += 1
                    target_update_steps.append(global_step)

            if (
                recorder is not None
                and log_interval
                and global_step % log_interval == 0
            ):
                recorder.record_training_step(
                    global_step=global_step,
                    epsilon=last_epsilon,
                    last_loss=last_loss,
                    last_q_value=last_q_value,
                    learning_rate=getattr(agent, "learning_rate", None),
                    optimization_steps=optimization_steps,
                    target_updates=target_updates,
                )

            if terminated or truncated:
                break
            if global_step >= max_env_steps:
                break

        recent_rewards.append(episode_reward)
        rolling_mean = (
            sum(recent_rewards) / len(recent_rewards)
            if recent_rewards
            else 0.0
        )

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if recorder is not None:
            recorder.record_episode(
                episode=episode_number,
                global_step=global_step,
                episode_reward=episode_reward,
                episode_length=episode_length,
                epsilon=last_epsilon,
                rolling_mean_reward=rolling_mean,
            )

        if on_episode_end is not None:
            on_episode_end(
                {
                    "episode": episode_number,
                    "global_step": global_step,
                    "episode_reward": episode_reward,
                    "episode_length": episode_length,
                    "epsilon": last_epsilon,
                    "rolling_mean_reward": rolling_mean,
                    "optimization_steps": optimization_steps,
                    "target_updates": target_updates,
                    "recent_rewards": list(recent_rewards),
                }
            )

        episode_number += 1

        if progress_every and (
            global_step % progress_every == 0
            or global_step >= max_env_steps
        ):
            print(
                f"step={global_step} episodes={len(episode_rewards)} "
                f"last_reward={episode_reward:.1f} "
                f"last_length={episode_length} "
                f"buffer_len={len(buffer)} "
                f"optimization_steps={optimization_steps} "
                f"target_updates={target_updates}"
            )

    return {
        "global_step": global_step,
        "episodes": len(episode_rewards),
        "episode_count": len(episode_rewards),
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "losses": losses,
        "target_update_steps": target_update_steps,
        "optimization_steps": optimization_steps,
        "target_updates": target_updates,
    }
