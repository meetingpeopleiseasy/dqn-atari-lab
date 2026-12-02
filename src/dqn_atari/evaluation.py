"""Independent policy evaluation and statistics."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import imageio.v2 as imageio

from .preprocessing import FrameStack


EpisodeResult = Dict[str, Any]
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

# ALE/Breakout-v5 ``full_action_space=False`` action mapping:
# 0 = NOOP, 1 = FIRE, 2 = RIGHT, 3 = LEFT.
FIRE_ACTION = 1


def build_evaluation_seeds(base_seed: int, episodes: int) -> List[int]:
    """Return ``[base_seed, base_seed+1, ..., base_seed+episodes-1]``.

    Rejects non-positive episode counts and ranges that exceed signed 64-bit
    integer limits instead of silently wrapping.
    """
    if int(episodes) <= 0:
        raise ValueError("episodes must be a positive integer.")
    base_seed = int(base_seed)
    seeds = [base_seed + i for i in range(int(episodes))]
    if any(s < INT64_MIN or s > INT64_MAX for s in seeds):
        raise ValueError(
            "evaluation seed range overflows signed 64-bit integers."
        )
    return seeds


def make_dqn_policy_factory(agent: Any) -> Callable[[int], Callable]:
    """Return a factory producing greedy DQN policies.

    The online network is put in eval mode once. Each episode uses
    ``agent.select_action(state, epsilon=0.0)``, which is already decorated
    with ``torch.no_grad``.
    """
    agent.online.eval()

    def factory(episode_index: int) -> Callable[[np.ndarray], int]:
        def policy(state: np.ndarray) -> int:
            return agent.select_action(state, 0.0)

        return policy

    return factory


def make_random_policy_factory(
    random_policy_seed: int, num_actions: int
) -> Callable[[int], Callable]:
    """Return a factory producing seeded random policies.

    Each episode uses an independent ``numpy`` RNG seeded with
    ``random_policy_seed + episode_index`` so action randomness is separated
    from the environment reset RNG and from other episodes.
    """

    def factory(episode_index: int) -> Callable[[np.ndarray], int]:
        rng = np.random.default_rng(int(random_policy_seed) + int(episode_index))

        def policy(state: np.ndarray) -> int:
            return int(rng.integers(0, int(num_actions)))

        return policy

    return factory


def evaluate_policy(
    env: Any,
    seeds: List[int],
    policy_factory: Callable[[int], Callable[[np.ndarray], int]],
    policy_name: str,
    checkpoint_id: str = "",
    stack_size: int = 4,
    image_size: tuple[int, int] = (84, 84),
) -> List[EpisodeResult]:
    """Run one policy on a fixed seed list using a fresh environment.

    Every episode resets its FrameStack and does not share observation history
    with the previous episode.
    """
    stack = FrameStack(stack_size=stack_size, frame_size=image_size)
    results: List[EpisodeResult] = []

    for episode_index, seed in enumerate(seeds, start=1):
        obs, info = env.reset(seed=int(seed))
        stack.reset()
        stack.append(obs)
        state = stack.state

        policy = policy_factory(episode_index - 1)
        episode_reward = 0.0
        episode_length = 0
        terminated = False
        truncated = False

        while True:
            action = policy(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            episode_length += 1

            if terminated or truncated:
                break

            stack.append(next_obs)
            state = stack.state

        end_reason = "terminated" if terminated else "truncated"
        results.append(
            {
                "policy": policy_name,
                "checkpoint_id": checkpoint_id,
                "episode": episode_index,
                "seed": int(seed),
                "episode_reward": episode_reward,
                "episode_length": episode_length,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "end_reason": end_reason,
            }
        )

    return results


def get_ale_lives(env: Any) -> int:
    """Return the current ALE lives count, failing loudly if unavailable."""
    unwrapped = getattr(env, "unwrapped", env)
    ale = getattr(unwrapped, "ale", None)
    if ale is None or not callable(getattr(ale, "lives", None)):
        raise RuntimeError(
            "The life-restart protocol requires env.unwrapped.ale.lives(); "
            "this environment does not expose it."
        )
    lives = ale.lives()
    if lives is None:
        raise RuntimeError("env.unwrapped.ale.lives() returned None.")
    return int(lives)


def _run_life_restart_episode(
    env: Any,
    seed: int,
    policy: Callable[[np.ndarray], int],
    stack_size: int,
    image_size: tuple[int, int],
    fire_action: int,
    render: bool,
) -> tuple[Dict[str, Any], List[Dict[str, Any]], Optional[List[np.ndarray]]]:
    """Run one episode under the life-restart protocol.

    Returns ``(stats, restart_events, frames)`` where ``frames`` is ``None``
    unless ``render`` is true. ``stats`` carries the per-episode diagnostics
    shared by evaluation and video replay.
    """
    obs, _ = env.reset(seed=int(seed))

    stack = FrameStack(stack_size=stack_size, frame_size=image_size)
    stack.append(obs)

    frames: List[np.ndarray] = []
    if render:
        frames.append(np.asarray(env.render()))

    episode_reward = 0.0
    episode_length = 0
    policy_steps = 0
    forced_fire_steps = 0
    life_loss_count = 0
    forced_restart_count = 0
    terminated = False
    truncated = False
    restart_events: List[Dict[str, Any]] = []

    # Initial forced FIRE (not counted as a life-loss restart).
    obs, reward, terminated, truncated, _ = env.step(int(fire_action))
    episode_reward += float(reward)
    episode_length += 1
    forced_fire_steps += 1
    if not (terminated or truncated):
        stack.append(obs)
    if render:
        frames.append(np.asarray(env.render()))

    while not (terminated or truncated):
        lives_before = get_ale_lives(env)
        action = policy(stack.state)
        obs, reward, terminated, truncated, _ = env.step(action)
        policy_steps += 1
        episode_reward += float(reward)
        episode_length += 1
        lives_after = get_ale_lives(env)

        if not (terminated or truncated):
            stack.append(obs)
        if render:
            frames.append(np.asarray(env.render()))

        life_lost = lives_after < lives_before
        if life_lost:
            life_loss_count += 1

        if life_lost and not terminated and not truncated:
            forced_restart_count += 1
            trigger_step = policy_steps
            trigger_lives_before = lives_before
            trigger_lives_after = lives_after

            obs, reward, terminated, truncated, _ = env.step(int(fire_action))
            forced_fire_steps += 1
            episode_reward += float(reward)
            episode_length += 1
            if not (terminated or truncated):
                stack.append(obs)
            if render:
                frames.append(np.asarray(env.render()))
            lives_after_fire = get_ale_lives(env)

            restart_events.append(
                {
                    "step": trigger_step,
                    "lives_before": trigger_lives_before,
                    "lives_after": trigger_lives_after,
                    "restart_action": int(fire_action),
                    "restart_reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "lives_after_fire": lives_after_fire,
                }
            )

    stats = {
        "episode_reward": episode_reward,
        "episode_length": episode_length,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "end_reason": "terminated" if terminated else "truncated",
        "initial_forced_fire": 1,
        "life_loss_count": life_loss_count,
        "forced_restart_count": forced_restart_count,
        "policy_steps": policy_steps,
        "forced_fire_steps": forced_fire_steps,
        "final_lives": get_ale_lives(env),
    }
    return stats, restart_events, (frames if render else None)


def evaluate_policy_life_restart(
    env: Any,
    seeds: List[int],
    policy_factory: Callable[[int], Callable[[np.ndarray], int]],
    policy_name: str,
    checkpoint_id: str = "",
    stack_size: int = 4,
    image_size: tuple[int, int] = (84, 84),
    fire_action: int = FIRE_ACTION,
) -> tuple[List[EpisodeResult], List[Dict[str, Any]]]:
    """Evaluate a policy under the life-loss-triggered restart protocol.

    Returns ``(results, restart_events)``. Every episode begins with exactly
    one forced FIRE. After any policy action that strictly decreases lives
    (``lives_after < lives_before``) without ``terminated`` or ``truncated``,
    exactly one further forced FIRE is issued before control returns to the
    policy. No fixed-interval FIRE is ever issued.
    """
    results: List[EpisodeResult] = []
    restart_events: List[Dict[str, Any]] = []

    for episode_index, seed in enumerate(seeds, start=1):
        policy = policy_factory(episode_index - 1)
        stats, events, _ = _run_life_restart_episode(
            env,
            int(seed),
            policy,
            int(stack_size),
            image_size,
            int(fire_action),
            render=False,
        )
        results.append(
            {
                "policy": policy_name,
                "checkpoint_id": checkpoint_id,
                "episode": episode_index,
                "seed": int(seed),
                **stats,
            }
        )
        for event in events:
            restart_events.append(
                {
                    "episode_id": int(episode_index),
                    "seed": int(seed),
                    "policy": policy_name,
                    **event,
                }
            )

    return results, restart_events


def record_episode_life_restart(
    env: Any,
    policy: Callable[[np.ndarray], int],
    seed: int,
    stack_size: int = 4,
    image_size: tuple[int, int] = (84, 84),
    fire_action: int = FIRE_ACTION,
) -> tuple[List[np.ndarray], Dict[str, Any], List[Dict[str, Any]]]:
    """Record one episode under the life-restart protocol.

    Returns ``(frames, stats, restart_events)``. The first frame is the
    initial observation and one frame is appended after every environment
    step.
    """
    stats, events, frames = _run_life_restart_episode(
        env,
        int(seed),
        policy,
        int(stack_size),
        image_size,
        int(fire_action),
        render=True,
    )
    assert frames is not None
    return frames, stats, events


def median_selection_record(results: List[EpisodeResult]) -> Dict[str, Any]:
    """Select the episode closest to the median reward.

    Ties are broken by the smallest episode index. Returns the median, the
    selected episode's index/seed/reward/length, and the absolute deviation.
    """
    if not results:
        raise ValueError("Cannot select a median episode from empty results.")

    selected = select_median_episode(results)
    rewards = [float(r["episode_reward"]) for r in results]
    median = float(np.median(rewards))
    return {
        "median": median,
        "selected_episode": int(selected["episode"]),
        "seed": int(selected["seed"]),
        "reward": float(selected["episode_reward"]),
        "episode_length": int(selected.get("episode_length", -1)),
        "absolute_deviation": abs(
            float(selected["episode_reward"]) - median
        ),
    }


def reward_distribution(results: List[EpisodeResult]) -> Dict[str, Any]:
    """Return the frequency of each distinct episode reward.

    The counts are sorted ascending by reward value and kept as a JSON-safe
    list of ``{"reward": float, "count": int}`` records so the underlying
    values are preserved.
    """
    if not results:
        raise ValueError("Cannot compute a distribution from empty results.")

    counts: dict[float, int] = {}
    for result in results:
        reward = float(result["episode_reward"])
        counts[reward] = counts.get(reward, 0) + 1

    return {
        "n_distinct": len(counts),
        "counts": [
            {"reward": float(reward), "count": int(count)}
            for reward, count in sorted(counts.items())
        ],
    }


def summarize_results(results: List[EpisodeResult]) -> Dict[str, Any]:
    """Compute policy statistics strictly from individual episode records."""
    if not results:
        raise ValueError("Cannot summarize an empty result list.")

    rewards = [float(r["episode_reward"]) for r in results]
    lengths = [int(r["episode_length"]) for r in results]

    return {
        "policy": results[0]["policy"],
        "n_episodes": len(results),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=0)),
        "median_reward": float(np.median(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_episode_length": float(np.mean(lengths)),
        "std_episode_length": float(np.std(lengths, ddof=0)),
        "min_episode_length": int(np.min(lengths)),
        "max_episode_length": int(np.max(lengths)),
        "median_episode_length": float(np.median(lengths)),
        "terminated_count": int(sum(1 for r in results if r["terminated"])),
        "truncated_count": int(sum(1 for r in results if r["truncated"])),
        "individual_rewards": rewards,
        "reward_distribution": reward_distribution(results),
    }


def _paired_differences(
    dqn_results: List[EpisodeResult],
    random_results: List[EpisodeResult],
) -> List[float]:
    """Return per-seed DQN-minus-Random differences after validating pairing."""
    if len(dqn_results) != len(random_results):
        raise ValueError("Paired comparison requires equal episode counts.")
    if [r["seed"] for r in dqn_results] != [r["seed"] for r in random_results]:
        raise ValueError("Paired comparison requires identical seed lists.")

    return [
        float(d["episode_reward"]) - float(r["episode_reward"])
        for d, r in zip(dqn_results, random_results)
    ]


def paired_comparison(
    dqn_results: List[EpisodeResult],
    random_results: List[EpisodeResult],
) -> Dict[str, Any]:
    """Compare DQN and Random rewards aligned by their shared seed order."""
    differences = _paired_differences(dqn_results, random_results)
    seeds = [int(r["seed"]) for r in dqn_results]

    return {
        "seeds": seeds,
        "per_seed_differences": differences,
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
        "std_difference": float(np.std(differences, ddof=0)),
        "n_pairs": len(differences),
        "dqn_wins": int(sum(1 for diff in differences if diff > 0)),
        "draws": int(sum(1 for diff in differences if diff == 0)),
        "random_wins": int(sum(1 for diff in differences if diff < 0)),
    }


def bootstrap_paired_difference_ci(
    dqn_results: List[EpisodeResult],
    random_results: List[EpisodeResult],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    """Return a descriptive paired percentile bootstrap interval.

    The per-seed paired differences are resampled with replacement and the
    2.5th/97.5th percentiles of the resampled means are reported as a 95%
    interval. With 20 evaluation episodes this is a descriptive interval, not
    evidence of statistical significance.
    """
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be a positive integer.")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be between 0 and 1 (exclusive).")

    differences = np.asarray(
        _paired_differences(dqn_results, random_results), dtype=float
    )
    n = differences.size
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_bootstrap), dtype=float)
    for _ in range(int(n_bootstrap)):
        indices = rng.integers(0, n, size=n)
        means[_] = float(np.mean(differences[indices]))

    alpha = 1.0 - float(confidence)
    return {
        "method": "paired percentile bootstrap",
        "n_bootstrap": int(n_bootstrap),
        "confidence": float(confidence),
        "seed": int(seed),
        "n_pairs": int(n),
        "mean_difference": float(np.mean(differences)),
        "ci_low": float(np.percentile(means, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))),
    }


def select_median_episode(results: List[EpisodeResult]) -> EpisodeResult:
    """Select the episode whose reward is closest to the median.

    Ties are broken by the smallest episode index. This rule is fixed before
    evaluation starts and never picks the best episode.
    """
    if not results:
        raise ValueError("Cannot select a median episode from empty results.")

    rewards = [float(r["episode_reward"]) for r in results]
    median = float(np.median(rewards))
    best_index = min(
        range(len(results)),
        key=lambda i: (
            abs(rewards[i] - median),
            int(results[i]["episode"]),
        ),
    )
    return results[best_index]


def record_episode(
    env: Any,
    policy: Callable[[np.ndarray], int],
    seed: int,
    stack_size: int = 4,
    image_size: tuple[int, int] = (84, 84),
) -> tuple[list[np.ndarray], Dict[str, Any]]:
    """Run one episode in a renderable environment and return frames + result."""
    stack = FrameStack(stack_size=stack_size, frame_size=image_size)
    obs, info = env.reset(seed=int(seed))
    stack.reset()
    stack.append(obs)
    state = stack.state

    frames = [np.asarray(env.render())]
    episode_reward = 0.0
    episode_length = 0
    terminated = False
    truncated = False

    while True:
        action = policy(state)
        next_obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += float(reward)
        episode_length += 1
        frames.append(np.asarray(env.render()))

        if terminated or truncated:
            break

        stack.append(next_obs)
        state = stack.state

    result = {
        "episode_reward": episode_reward,
        "episode_length": episode_length,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "end_reason": "terminated" if terminated else "truncated",
    }
    return frames, result


def save_gif(
    frames: list[np.ndarray], path: str | Path, fps: int = 15
) -> None:
    """Save frames as a GIF, creating the parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, [np.asarray(f) for f in frames], duration=1 / fps, loop=0)


def write_evaluation_outputs(
    output_dir: str | Path,
    evaluation_id: str,
    config: Dict[str, Any],
    metadata: Dict[str, Any],
    dqn_results: Optional[List[EpisodeResult]],
    random_results: Optional[List[EpisodeResult]],
    summary: Dict[str, Any],
    extra_fields: Optional[List[str]] = None,
) -> None:
    """Write metadata.json, config.json, episode_results.csv, and summary.json.

    ``extra_fields``, when provided, are appended to the episode CSV columns
    so protocol-specific diagnostics can be persisted alongside the standard
    fields.
    """
    out_dir = Path(output_dir)
    # The caller is responsible for creating a unique directory without
    # overwriting an existing evaluation. This call only ensures the path
    # exists before writing files.
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    fields = [
        "policy",
        "checkpoint_id",
        "episode",
        "seed",
        "episode_reward",
        "episode_length",
        "terminated",
        "truncated",
        "end_reason",
    ] + list(extra_fields or [])
    with open(out_dir / "episode_results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for results in (dqn_results, random_results):
            for row in results or []:
                writer.writerow(row)
        f.flush()

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


RESTART_EVENT_FIELDS = [
    "episode_id",
    "seed",
    "policy",
    "step",
    "lives_before",
    "lives_after",
    "restart_action",
    "restart_reward",
    "terminated",
    "truncated",
    "lives_after_fire",
]


def write_restart_events(
    output_dir: str | Path,
    events: List[Dict[str, Any]],
) -> None:
    """Write ``restart_events.csv`` for the life-restart protocol."""
    out_dir = Path(output_dir)
    with open(
        out_dir / "restart_events.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=RESTART_EVENT_FIELDS)
        writer.writeheader()
        for event in events:
            writer.writerow(event)
        f.flush()
