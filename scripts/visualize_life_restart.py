"""Post-processing for a life-restart evaluation directory.

Reads only the real evaluation outputs (summary.json, episode_results.csv,
restart_events.csv, config.json, metadata.json) and produces:

- median_selection.csv
- plots/{reward_distribution,policy_reward_comparison,paired_differences}.png
- videos/{dqn,random}_median_episode.gif
- video_replay_audit.csv
- visualization_metadata.json

The video replay re-runs the selected median episodes under the exact same
life-loss-triggered restart protocol used by the formal evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import ale_py
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
    make_dqn_policy_factory,
    make_random_policy_factory,
    median_selection_record,
    record_episode_life_restart,
    save_gif,
)


MEDIAN_SELECTION_FIELDS = [
    "policy",
    "median",
    "selected_episode",
    "seed",
    "reward",
    "episode_length",
    "absolute_deviation",
]

AUDIT_FIELDS = [
    "policy",
    "episode",
    "seed",
    "original_reward",
    "replay_reward",
    "original_episode_length",
    "replay_episode_length",
    "original_life_loss_count",
    "replay_life_loss_count",
    "original_forced_restart_count",
    "replay_forced_restart_count",
    "original_terminated",
    "replay_terminated",
    "original_truncated",
    "replay_truncated",
    "reward_matches",
    "length_matches",
    "life_loss_matches",
    "restart_matches",
    "end_reason_matches",
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows_for_policy(rows: List[Dict[str, str]], policy: str) -> List[Dict[str, Any]]:
    selected = []
    for row in rows:
        if row["policy"] != policy:
            continue
        selected.append(
            {
                "episode": int(row["episode"]),
                "seed": int(row["seed"]),
                "episode_reward": float(row["episode_reward"]),
                "episode_length": int(row["episode_length"]),
                "terminated": row["terminated"].lower() == "true",
                "truncated": row["truncated"].lower() == "true",
                "life_loss_count": int(row["life_loss_count"]),
                "forced_restart_count": int(row["forced_restart_count"]),
            }
        )
    return selected


def plot_reward_distribution(
    dqn_rows: List[Dict[str, Any]],
    random_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, rows, label, color in (
        (axes[0], dqn_rows, "DQN", "tab:blue"),
        (axes[1], random_rows, "Random", "tab:orange"),
    ):
        rewards = [row["episode_reward"] for row in rows]
        values, counts = np.unique(rewards, return_counts=True)
        ax.bar([str(int(v)) for v in values], counts, color=color)
        ax.set_xlabel("episode reward")
        ax.set_ylabel("frequency")
        ax.set_title(f"{label} reward distribution (n={len(rewards)})")
        ax.set_ylim(0, max(counts) * 1.15 if len(counts) else 1)
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_policy_reward_comparison(
    dqn_rows: List[Dict[str, Any]],
    random_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    seeds = [row["seed"] for row in dqn_rows]
    dqn_rewards = [row["episode_reward"] for row in dqn_rows]
    random_rewards = [row["episode_reward"] for row in random_rows]
    x = np.arange(len(seeds))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(
        x - width / 2,
        dqn_rewards,
        width,
        label=(
            f"DQN (mean={np.mean(dqn_rewards):.2f}, "
            f"median={np.median(dqn_rewards):.2f})"
        ),
        color="tab:blue",
    )
    ax.bar(
        x + width / 2,
        random_rewards,
        width,
        label=(
            f"Random (mean={np.mean(random_rewards):.2f}, "
            f"median={np.median(random_rewards):.2f})"
        ),
        color="tab:orange",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([str(seed) for seed in seeds], rotation=45, fontsize=8)
    ax.set_xlabel("evaluation seed")
    ax.set_ylabel("episode reward")
    ax.set_title("DQN vs Random episode reward (n=20 each)")
    ax.set_ylim(0, max(max(dqn_rewards), max(random_rewards)) * 1.1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_paired_differences(
    dqn_rows: List[Dict[str, Any]],
    random_rows: List[Dict[str, Any]],
    summary: Dict[str, Any],
    out_path: Path,
) -> None:
    seeds = [row["seed"] for row in dqn_rows]
    dqn_by_seed = {row["seed"]: row["episode_reward"] for row in dqn_rows}
    random_by_seed = {
        row["seed"]: row["episode_reward"] for row in random_rows
    }
    differences = [dqn_by_seed[seed] - random_by_seed[seed] for seed in seeds]

    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["tab:blue" if diff >= 0 else "tab:red" for diff in differences]
    ax.bar(np.arange(len(seeds)), differences, color=colors)
    ax.axhline(0.0, color="black", linewidth=1)

    mean_difference = float(np.mean(differences))
    ax.axhline(
        mean_difference,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"mean difference = {mean_difference:.2f}",
    )
    bootstrap_ci = (
        (summary or {}).get("paired_comparison", {}).get("bootstrap_ci")
    )
    if bootstrap_ci:
        ax.axhspan(
            bootstrap_ci["ci_low"],
            bootstrap_ci["ci_high"],
            color="gray",
            alpha=0.2,
            label=(
                f"95% bootstrap CI "
                f"[{bootstrap_ci['ci_low']:.2f}, {bootstrap_ci['ci_high']:.2f}]"
            ),
        )

    ax.set_xticks(np.arange(len(seeds)))
    ax.set_xticklabels([str(seed) for seed in seeds], rotation=45, fontsize=8)
    ax.set_xlabel("evaluation seed")
    ax.set_ylabel("DQN - Random reward")
    ax.set_title("Paired per-seed reward differences (n=20)")
    low = min(0, min(differences))
    high = max(0, max(differences))
    pad = (high - low) * 0.1 + 1
    ax.set_ylim(low - pad, high + pad)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def replay_episode(
    policy_name: str,
    selected: Dict[str, Any],
    config: Dict[str, Any],
    metadata: Dict[str, Any],
    checkpoint_path: Path,
) -> tuple[List[np.ndarray], Dict[str, Any], List[Dict[str, Any]]]:
    env_id = metadata["environment_id"]
    env_kwargs = dict(metadata.get("environment_spec_kwargs", {}))
    env_kwargs.pop("render_mode", None)
    env = gym.make(env_id, render_mode="rgb_array", **env_kwargs)
    num_actions = int(env.action_space.n)

    if policy_name == "dqn":
        checkpoint = load_weights_checkpoint(checkpoint_path)
        agent = DQNAgent(
            num_actions=int(checkpoint["num_actions"]),
            in_channels=int(checkpoint["in_channels"]),
            learning_rate=float(config.get("learning_rate", 1e-4)),
            gamma=float(config.get("gamma", 0.99)),
            device="cpu",
            max_grad_norm=float(config.get("max_grad_norm", 10.0)),
        )
        load_weights_into_agent(agent, checkpoint)
        policy = make_dqn_policy_factory(agent)(selected["selected_episode"] - 1)
    else:
        random_policy_seed = int(
            metadata.get("random_policy_seed", metadata.get("base_seed", 1234))
        )
        policy = make_random_policy_factory(
            random_policy_seed, num_actions
        )(selected["selected_episode"] - 1)

    frames, stats, events = record_episode_life_restart(
        env,
        policy,
        selected["seed"],
        stack_size=int(config["frame_stack_size"]),
        image_size=tuple(config["image_size"]),
        fire_action=FIRE_ACTION,
    )
    env.close()
    return frames, stats, events


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize and replay a life-restart evaluation."
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=ROOT / "outputs" / "evaluations" / "eval_500k_life_restart",
    )
    args = parser.parse_args()

    eval_dir = args.eval_dir
    summary = load_json(eval_dir / "summary.json")
    metadata = load_json(eval_dir / "metadata.json")
    config = load_json(eval_dir / "config.json")
    rows = load_csv_rows(eval_dir / "episode_results.csv")

    dqn_rows = rows_for_policy(rows, "dqn")
    random_rows = rows_for_policy(rows, "random")

    dqn_selection = median_selection_record(dqn_rows)
    random_selection = median_selection_record(random_rows)

    # 1. Median selection CSV.
    with open(
        eval_dir / "median_selection.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=MEDIAN_SELECTION_FIELDS)
        writer.writeheader()
        writer.writerow({"policy": "dqn", **dqn_selection})
        writer.writerow({"policy": "random", **random_selection})
        f.flush()

    # 2. Figures.
    plots_dir = eval_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_reward_distribution(
        dqn_rows, random_rows, plots_dir / "reward_distribution.png"
    )
    plot_policy_reward_comparison(
        dqn_rows, random_rows, plots_dir / "policy_reward_comparison.png"
    )
    plot_paired_differences(
        dqn_rows, random_rows, summary, plots_dir / "paired_differences.png"
    )

    # 3. Median episode replay.
    checkpoint_path = (
        ROOT / summary["checkpoint_path"]
    ).resolve() if summary.get("checkpoint_path") else None
    videos_dir = eval_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    audit_rows: List[Dict[str, Any]] = []
    replay_summary: Dict[str, Any] = {}
    selections = {"dqn": dqn_selection, "random": random_selection}
    for policy_name in ("dqn", "random"):
        selected = selections[policy_name]
        original = next(
            row
            for row in (dqn_rows if policy_name == "dqn" else random_rows)
            if row["episode"] == selected["selected_episode"]
        )

        frames, stats, _ = replay_episode(
            policy_name, selected, config, metadata, checkpoint_path
        )
        save_gif(frames, videos_dir / f"{policy_name}_median_episode.gif")

        audit = {
            "policy": policy_name,
            "episode": selected["selected_episode"],
            "seed": selected["seed"],
            "original_reward": selected["reward"],
            "replay_reward": stats["episode_reward"],
            "original_episode_length": selected["episode_length"],
            "replay_episode_length": stats["episode_length"],
            "original_life_loss_count": original["life_loss_count"],
            "replay_life_loss_count": stats["life_loss_count"],
            "original_forced_restart_count": original["forced_restart_count"],
            "replay_forced_restart_count": stats["forced_restart_count"],
            "original_terminated": original["terminated"],
            "replay_terminated": stats["terminated"],
            "original_truncated": original["truncated"],
            "replay_truncated": stats["truncated"],
            "reward_matches": selected["reward"] == stats["episode_reward"],
            "length_matches": (
                selected["episode_length"] == stats["episode_length"]
            ),
            "life_loss_matches": (
                original["life_loss_count"] == stats["life_loss_count"]
            ),
            "restart_matches": (
                original["forced_restart_count"] == stats["forced_restart_count"]
            ),
            "end_reason_matches": (
                original["terminated"] == stats["terminated"]
                and original["truncated"] == stats["truncated"]
            ),
        }
        audit_rows.append(audit)
        replay_summary[policy_name] = audit

    with open(
        eval_dir / "video_replay_audit.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        for audit in audit_rows:
            writer.writerow(audit)
        f.flush()

    # 4. Visualization metadata.
    visualization_metadata = {
        "source_evaluation": str(eval_dir),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_name": summary.get("protocol_name"),
        "protocol_version": summary.get("protocol_version"),
        "median_selection": {
            "dqn": dqn_selection,
            "random": random_selection,
        },
        "replay": replay_summary,
        "local_runtime": {
            "python_version": sys.version.split()[0],
            "gymnasium_version": gym.__version__,
            "ale_py_version": ale_py.__version__,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "device": "cpu",
        },
        "outputs": [
            "median_selection.csv",
            "video_replay_audit.csv",
            "plots/reward_distribution.png",
            "plots/policy_reward_comparison.png",
            "plots/paired_differences.png",
            "videos/dqn_median_episode.gif",
            "videos/random_median_episode.gif",
        ],
    }
    (eval_dir / "visualization_metadata.json").write_text(
        json.dumps(visualization_metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(replay_summary, indent=2))


if __name__ == "__main__":
    main()
