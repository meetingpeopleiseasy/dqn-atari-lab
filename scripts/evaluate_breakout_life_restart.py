"""Evaluate DQN/Random under a life-loss-triggered restart protocol.

This is a distinct evaluation protocol, not the original greedy evaluation.
Every episode starts with one forced FIRE, and a further single forced FIRE is
issued immediately after a policy action loses a life while neither
``terminated`` nor ``truncated`` is set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import ale_py
import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dqn_atari.agent import DQNAgent
from src.dqn_atari.checkpoint import (
    load_weights_checkpoint,
    load_weights_into_agent,
)
from src.dqn_atari.evaluation import (
    FIRE_ACTION,
    bootstrap_paired_difference_ci,
    build_evaluation_seeds,
    evaluate_policy_life_restart,
    make_dqn_policy_factory,
    make_random_policy_factory,
    paired_comparison,
    summarize_results,
    write_evaluation_outputs,
    write_restart_events,
)
from src.dqn_atari.instrumentation import create_experiment_dir


DEFAULT_CONFIG = ROOT / "configs" / "breakout.json"
PROTOCOL_NAME = "life-loss-triggered environment restart"
PROTOCOL_VERSION = "1.0"

EXTRA_EPISODE_FIELDS = [
    "initial_forced_fire",
    "life_loss_count",
    "forced_restart_count",
    "policy_steps",
    "forced_fire_steps",
    "final_lives",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Breakout with the life-loss restart protocol."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/evaluations")
    )
    parser.add_argument(
        "--eval-id", type=str, default="eval_500k_life_restart"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-frames-per-episode", type=int, default=None)
    parser.add_argument("--random-only", action="store_true")
    parser.add_argument("--dqn-only", action="store_true")
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=0,
        help="Number of paired bootstrap resamples for a descriptive "
             "95%% CI (0 disables).",
    )
    args = parser.parse_args()

    if args.random_only and args.dqn_only:
        parser.error("--random-only and --dqn-only are mutually exclusive.")
    if args.episodes <= 0:
        parser.error("--episodes must be a positive integer.")
    if args.bootstrap_iters < 0:
        parser.error("--bootstrap-iters must be >= 0.")
    if args.seed is None:
        parser.error("--seed is required (Stage 4.0 froze base_seed=1234).")

    base_config = json.loads(args.config.read_text())
    resolved = dict(base_config)
    if args.seed is not None:
        resolved["seed"] = args.seed
    if args.episodes is not None:
        resolved["evaluation_episodes"] = args.episodes
    if args.output_dir is not None:
        resolved["output_dir"] = str(args.output_dir)
    if args.device is not None:
        resolved["device"] = args.device
    if args.max_frames_per_episode is not None:
        resolved["max_frames_per_episode"] = args.max_frames_per_episode

    seed = int(args.seed)
    episodes = int(resolved.get("evaluation_episodes", 20))
    device = None if resolved.get("device", "auto") == "auto" else resolved["device"]
    random_policy_seed = int(resolved.get("random_policy_seed", seed))

    policies = []
    if not args.dqn_only:
        policies.append("random")
    if not args.random_only:
        policies.append("dqn")

    if "dqn" in policies and args.checkpoint is None:
        parser.error("--checkpoint is required unless --random-only is used.")
    if args.bootstrap_iters > 0 and (
        "dqn" not in policies or "random" not in policies
    ):
        parser.error(
            "--bootstrap-iters requires both DQN and Random evaluation."
        )

    gym.register_envs(ale_py)
    env_kwargs = {}
    if resolved.get("max_frames_per_episode") is not None:
        env_kwargs["max_num_frames_per_episode"] = int(
            resolved["max_frames_per_episode"]
        )
    env = gym.make(resolved["env_id"], render_mode=None, **env_kwargs)

    try:
        evaluation_seeds = build_evaluation_seeds(seed, episodes)
    except ValueError as exc:
        parser.error(str(exc))

    eval_dir, eval_id = create_experiment_dir(
        resolved["output_dir"], run_id=args.eval_id
    )

    dqn_results = None
    random_results = None
    dqn_events = []
    random_events = []
    checkpoint_global_step = None
    checkpoint_path = None
    agent = None
    num_actions = int(env.action_space.n)

    if "dqn" in policies:
        checkpoint = load_weights_checkpoint(args.checkpoint)
        if int(env.action_space.n) != int(checkpoint["num_actions"]):
            raise ValueError(
                "Checkpoint action count does not match environment action "
                "space."
            )
        if checkpoint.get("config", {}).get("env_id") != resolved["env_id"]:
            print(
                "WARNING: checkpoint was trained with "
                f"{checkpoint.get('config', {}).get('env_id')!r}, but "
                f"evaluation uses {resolved['env_id']!r}."
            )

        agent = DQNAgent(
            num_actions=int(checkpoint["num_actions"]),
            in_channels=int(checkpoint["in_channels"]),
            learning_rate=float(resolved.get("learning_rate", 1e-4)),
            gamma=float(resolved.get("gamma", 0.99)),
            device=device,
            max_grad_norm=float(resolved.get("max_grad_norm", 10.0)),
        )
        load_weights_into_agent(agent, checkpoint)
        checkpoint_global_step = int(checkpoint["global_step"])
        checkpoint_path = str(args.checkpoint)

        dqn_results, dqn_events = evaluate_policy_life_restart(
            env,
            evaluation_seeds,
            make_dqn_policy_factory(agent),
            policy_name="dqn",
            checkpoint_id=args.checkpoint.name,
            stack_size=int(resolved["frame_stack_size"]),
            image_size=tuple(resolved["image_size"]),
            fire_action=FIRE_ACTION,
        )

    if "random" in policies:
        random_results, random_events = evaluate_policy_life_restart(
            env,
            evaluation_seeds,
            make_random_policy_factory(
                random_policy_seed, int(env.action_space.n)
            ),
            policy_name="random",
            checkpoint_id="",
            stack_size=int(resolved["frame_stack_size"]),
            image_size=tuple(resolved["image_size"]),
            fire_action=FIRE_ACTION,
        )

    env_spec_kwargs = dict(
        getattr(getattr(env, "spec", None), "kwargs", {}) or {}
    )
    action_space_str = str(getattr(env, "action_space", None))
    observation_space_str = str(getattr(env, "observation_space", None))
    env.close()

    summary: dict[str, Any] = {
        "evaluation_id": eval_id,
        "protocol_name": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "initial_fire_enabled": True,
        "life_loss_restart_enabled": True,
        "restart_trigger": (
            "lives_after < lives_before and not terminated and not truncated"
        ),
        "restart_action": FIRE_ACTION,
        "restart_action_name": "FIRE",
        "restart_step_definition": (
            "1-based index of the policy action whose execution detected "
            "the life loss"
        ),
        "checkpoint_path": checkpoint_path,
        "config_path": str(args.config),
        "seeds": evaluation_seeds,
        "episodes_per_policy": episodes,
    }

    def _attach_policy_summary(policy_name, results):
        if results is None:
            return
        policy_summary = summarize_results(results)
        policy_summary["life_loss_count_total"] = int(
            sum(r["life_loss_count"] for r in results)
        )
        policy_summary["forced_restart_count_total"] = int(
            sum(r["forced_restart_count"] for r in results)
        )
        summary[policy_name] = policy_summary

    _attach_policy_summary("dqn", dqn_results)
    _attach_policy_summary("random", random_results)

    if dqn_results is not None and random_results is not None:
        summary["paired_comparison"] = paired_comparison(
            dqn_results, random_results
        )
        if args.bootstrap_iters > 0:
            summary["paired_comparison"]["bootstrap_ci"] = (
                bootstrap_paired_difference_ci(
                    dqn_results,
                    random_results,
                    n_bootstrap=args.bootstrap_iters,
                    confidence=0.95,
                    seed=0,
                )
            )

    metadata = {
        "evaluation_id": eval_id,
        "evaluation_start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_name": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "checkpoint_path": checkpoint_path,
        "checkpoint_identifier": (
            Path(checkpoint_path).name if checkpoint_path else None
        ),
        "checkpoint_global_step": checkpoint_global_step,
        "policy_types": policies,
        "environment_id": resolved["env_id"],
        "environment_spec_kwargs": env_spec_kwargs,
        "action_space": action_space_str,
        "observation_space": observation_space_str,
        "image_size": resolved["image_size"],
        "frame_stack_size": resolved["frame_stack_size"],
        "evaluation_episodes": episodes,
        "base_seed": seed,
        "evaluation_seeds": evaluation_seeds,
        "random_policy_seed": random_policy_seed,
        "device": str(device or "auto"),
        "std_ddof": 0,
        "python_version": sys.version.split()[0],
        "gymnasium_version": gym.__version__,
        "ale_py_version": ale_py.__version__,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }

    write_evaluation_outputs(
        eval_dir,
        eval_id,
        resolved,
        metadata,
        dqn_results,
        random_results,
        summary,
        extra_fields=EXTRA_EPISODE_FIELDS,
    )
    write_restart_events(eval_dir, dqn_events + random_events)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
