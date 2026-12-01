"""Training completion and final checkpoint persistence."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

from .checkpoint import final_checkpoint_name, save_weights_checkpoint


def finalize_training(
    run_dir: str | Path,
    run_id: str,
    agent: Any,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    target_global_step: int,
    recorder: Any,
    start_time: float,
    seed: Any,
) -> Dict[str, Any]:
    """Save the final weights checkpoint and write the run summary.

    The final checkpoint is saved on every normal return path, regardless of
    whether the episode count is divisible by the checkpoint interval. If the
    save fails, the exception propagates and no successful summary is written.
    """
    final_name = final_checkpoint_name(
        int(metrics["global_step"]), int(target_global_step)
    )
    final_checkpoint_path = Path(run_dir) / "checkpoints" / final_name
    save_weights_checkpoint(
        final_checkpoint_path,
        agent,
        int(metrics["global_step"]),
        config,
        episode_count=int(metrics["episode_count"]),
    )

    recent_rewards = metrics["episode_rewards"]
    completion_status = (
        "completed"
        if int(metrics["global_step"]) == int(target_global_step)
        else "incomplete"
    )
    summary: Dict[str, Any] = {
        "run_id": run_id,
        "seed": seed,
        "config": config,
        "global_step": metrics["global_step"],
        "optimization_steps": metrics["optimization_steps"],
        "target_updates": metrics["target_updates"],
        "episode_count": metrics["episode_count"],
        "completion_status": completion_status,
        "elapsed_seconds": round(time.time() - start_time, 3),
        "mean_episode_reward_all_episodes": (
            sum(recent_rewards) / len(recent_rewards)
            if recent_rewards
            else None
        ),
        "last_rolling_mean_reward": (
            sum(recent_rewards[-int(config["rolling_window"]):])
            / min(len(recent_rewards), int(config["rolling_window"]))
            if recent_rewards
            else None
        ),
        "logs": {
            "training_log": str(Path(run_dir) / "training_log.csv"),
            "episode_log": str(Path(run_dir) / "episode_log.csv"),
        },
        "checkpoints_dir": str(Path(run_dir) / "checkpoints"),
        "final_checkpoint": str(final_checkpoint_path),
    }
    recorder.write_summary(summary)
    return summary
