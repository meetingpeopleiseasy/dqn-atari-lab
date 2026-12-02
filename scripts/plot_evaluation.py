"""Render figures from a completed evaluation directory.

This script reads only the real evaluation outputs produced by
``scripts/evaluate_breakout.py`` (``summary.json`` and ``episode_results.csv``).
It never simulates or fabricates data.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def load_episode_rows(eval_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load per-episode records grouped by policy from the real CSV."""
    csv_path = eval_dir / "episode_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"missing evaluation CSV: {csv_path}")

    rows: Dict[str, List[Dict[str, Any]]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            policy = row["policy"]
            rows.setdefault(policy, []).append(
                {
                    "episode": int(row["episode"]),
                    "seed": int(row["seed"]),
                    "reward": float(row["episode_reward"]),
                    "length": int(row["episode_length"]),
                }
            )
    return rows


def plot_reward_distribution(rows: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    policies = ["dqn", "random"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, policy in zip(axes, policies):
        policy_rows = rows.get(policy, [])
        if not policy_rows:
            ax.text(0.5, 0.5, f"{policy}: no data", ha="center", va="center")
            ax.set_title(policy)
            continue
        rewards = [row["reward"] for row in policy_rows]
        values, counts = np.unique(rewards, return_counts=True)
        color = "tab:blue" if policy == "dqn" else "tab:orange"
        ax.bar([str(v) for v in values], counts, color=color)
        ax.set_xlabel("episode reward")
        ax.set_ylabel("count")
        ax.set_title(f"{policy} reward distribution (n={len(rewards)})")
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_comparison(rows: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    dqn_by_seed = {row["seed"]: row["reward"] for row in rows.get("dqn", [])}
    random_by_seed = {row["seed"]: row["reward"] for row in rows.get("random", [])}
    seeds = sorted(set(dqn_by_seed) | set(random_by_seed))
    x = np.arange(len(seeds))
    dqn_rewards = [dqn_by_seed.get(seed, np.nan) for seed in seeds]
    random_rewards = [random_by_seed.get(seed, np.nan) for seed in seeds]

    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, dqn_rewards, width, label="DQN (greedy)", color="tab:blue")
    ax.bar(x + width / 2, random_rewards, width, label="Random", color="tab:orange")
    ax.axhline(np.nanmean(dqn_rewards), color="tab:blue", linestyle="--", linewidth=1)
    ax.axhline(np.nanmean(random_rewards), color="tab:orange", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(seed) for seed in seeds], rotation=45, fontsize=8)
    ax.set_xlabel("evaluation seed")
    ax.set_ylabel("episode reward")
    ax.set_title("DQN vs Random per-seed episode reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_paired_differences(
    rows: Dict[str, List[Dict[str, Any]]],
    summary: Dict[str, Any],
    out_path: Path,
) -> None:
    dqn_by_seed = {row["seed"]: row["reward"] for row in rows.get("dqn", [])}
    random_by_seed = {row["seed"]: row["reward"] for row in rows.get("random", [])}
    seeds = sorted(set(dqn_by_seed) & set(random_by_seed))
    differences = [dqn_by_seed[seed] - random_by_seed[seed] for seed in seeds]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(differences))
    colors = ["tab:blue" if diff >= 0 else "tab:red" for diff in differences]
    ax.bar(x, differences, color=colors)
    ax.axhline(0.0, color="black", linewidth=1)

    mean_difference = float(np.mean(differences)) if differences else 0.0
    ax.axhline(
        mean_difference,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"mean difference = {mean_difference:.3f}",
    )

    bootstrap_ci = (
        (summary or {})
        .get("paired_comparison", {})
        .get("bootstrap_ci")
    )
    if bootstrap_ci:
        ax.axhspan(
            bootstrap_ci["ci_low"],
            bootstrap_ci["ci_high"],
            color="gray",
            alpha=0.2,
            label=(
                f"95% bootstrap CI "
                f"[{bootstrap_ci['ci_low']:.3f}, {bootstrap_ci['ci_high']:.3f}]"
            ),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(seed) for seed in seeds], rotation=45, fontsize=8)
    ax.set_xlabel("evaluation seed")
    ax.set_ylabel("DQN - Random reward")
    ax.set_title("Paired per-seed reward differences")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot evaluation results.")
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for the PNG files (default: <eval-dir>/plots).",
    )
    args = parser.parse_args()

    summary_path = args.eval_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    rows = load_episode_rows(args.eval_dir)

    out_dir = args.output_dir or (args.eval_dir / "plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_reward_distribution(rows, out_dir / "reward_distribution.png")
    plot_comparison(rows, out_dir / "dqn_random_comparison.png")
    plot_paired_differences(rows, summary, out_dir / "paired_differences.png")
    print(f"wrote plots to {out_dir}")


if __name__ == "__main__":
    main()
