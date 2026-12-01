"""Focused DQN training entry point for Atari Breakout."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.checkpoint import (
    load_resume_checkpoint,
    load_weights_into_agent,
    save_resume_checkpoint,
    save_weights_checkpoint,
)
from src.dqn_atari.completion import finalize_training
from src.dqn_atari.instrumentation import (
    Recorder,
    collect_metadata,
    create_experiment_dir,
)
from src.dqn_atari.replay_buffer import ReplayBuffer
from src.dqn_atari.train import train_breakout


DEFAULT_CONFIG = ROOT / "configs" / "breakout.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN on Breakout.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Environment steps for this invocation. On resume "
                             "this means additional steps.")
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                        help="Save checkpoints every this many episodes.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to a training_resume checkpoint.")
    parser.add_argument("--save-replay-buffer", action="store_true",
                        help="Include the replay buffer in resume checkpoints.")
    args = parser.parse_args()

    base_config = json.loads(args.config.read_text())
    resolved = dict(base_config)
    if args.seed is not None:
        resolved["seed"] = args.seed
    if args.max_steps is not None:
        resolved["max_steps"] = args.max_steps
    if args.log_interval is not None:
        resolved["log_interval"] = args.log_interval
    if args.checkpoint_interval is not None:
        resolved["checkpoint_interval"] = args.checkpoint_interval
    if args.output_dir is not None:
        resolved["output_dir"] = str(args.output_dir)
    if args.device is not None:
        resolved["device"] = args.device
    if args.save_replay_buffer:
        resolved["save_replay_buffer"] = True

    seed = resolved.get("seed")
    device = None if resolved.get("device", "auto") == "auto" else resolved["device"]

    gym.register_envs(ale_py)
    env = gym.make(resolved["env_id"], render_mode=None)

    run_dir, run_id = create_experiment_dir(
        resolved["output_dir"],
        run_id=f"run_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    start_time = time.time()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S")

    # Seed only fresh runs; a resume restores saved RNG states instead.
    if args.resume is None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    agent = DQNAgent(
        num_actions=env.action_space.n,
        in_channels=int(resolved["frame_stack_size"]),
        learning_rate=float(resolved["learning_rate"]),
        gamma=float(resolved["gamma"]),
        device=device,
        max_grad_norm=float(resolved["max_grad_norm"]),
    )
    buffer = ReplayBuffer(
        capacity=int(resolved["replay_capacity"]),
        stack_size=int(resolved["frame_stack_size"]),
        frame_size=tuple(resolved["image_size"]),
        seed=seed,
    )

    if args.resume is not None:
        checkpoint = load_resume_checkpoint(args.resume)
        load_weights_into_agent(agent, checkpoint)
        agent.optimizer.load_state_dict(checkpoint["optimizer_state"])

        rng = checkpoint["rng_states"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])

        if checkpoint.get("replay_included"):
            buffer.load_state_dict(checkpoint["replay_state"])
        else:
            print(
                "WARNING: resume checkpoint has no replay buffer; "
                "continuing as a warm-start."
            )

        counters = dict(checkpoint["counters"])
    else:
        counters = {
            "global_step": 0,
            "optimization_steps": 0,
            "target_updates": 0,
            "episode_count": 0,
            "recent_rewards": [],
        }

    metadata = collect_metadata(
        env, resolved, seed, str(device or "auto"), start_time_str
    )
    recorder = Recorder(run_dir, run_id, resolved, metadata)

    checkpoint_interval = int(resolved.get("checkpoint_interval", 0))
    save_replay = bool(resolved.get("save_replay_buffer", False))

    def on_episode_end(context: dict) -> None:
        if checkpoint_interval and context["episode"] % checkpoint_interval == 0:
            counters.update(
                {
                    "global_step": context["global_step"],
                    "optimization_steps": context["optimization_steps"],
                    "target_updates": context["target_updates"],
                    "episode_count": context["episode"],
                    "recent_rewards": context["recent_rewards"],
                }
            )
            rng_states = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            }
            checkpoints_dir = run_dir / "checkpoints"
            save_resume_checkpoint(
                checkpoints_dir / f"resume_episode_{context['episode']}.pt",
                agent,
                counters,
                rng_states,
                resolved,
                buffer=buffer,
                include_replay=save_replay,
            )
            save_weights_checkpoint(
                checkpoints_dir / f"weights_step_{context['global_step']}.pt",
                agent,
                context["global_step"],
                resolved,
            )

    target_global_step = int(resolved["max_steps"])
    if args.resume is not None:
        target_global_step = counters.get("global_step", 0) + int(
            resolved["max_steps"]
        )

    metrics = train_breakout(
        env=env,
        agent=agent,
        buffer=buffer,
        config=resolved,
        max_env_steps=target_global_step,
        seed=seed,
        progress_every=int(resolved.get("log_interval", 1000)),
        recorder=recorder,
        log_interval=int(resolved.get("log_interval", 1000)),
        rolling_window=int(resolved.get("rolling_window", 100)),
        on_episode_end=on_episode_end,
        initial_global_step=counters.get("global_step", 0),
        initial_optimization_steps=counters.get("optimization_steps", 0),
        initial_target_updates=counters.get("target_updates", 0),
        initial_episode_count=counters.get("episode_count", 0),
        initial_recent_rewards=tuple(counters.get("recent_rewards", [])),
    )

    summary = finalize_training(
        run_dir=run_dir,
        run_id=run_id,
        agent=agent,
        config=resolved,
        metrics=metrics,
        target_global_step=target_global_step,
        recorder=recorder,
        start_time=start_time,
        seed=seed,
    )
    recorder.close()
    env.close()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
