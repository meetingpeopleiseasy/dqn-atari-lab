"""Experiment directory, CSV logging, metadata, and summary helpers."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
import torch

import ale_py


EPISODE_FIELDS = [
    "run_id",
    "episode",
    "global_step",
    "episode_reward",
    "episode_length",
    "epsilon",
    "rolling_mean_reward",
]

TRAINING_FIELDS = [
    "run_id",
    "global_step",
    "epsilon",
    "last_loss",
    "last_q_value",
    "learning_rate",
    "optimization_steps",
    "target_updates",
]


def create_experiment_dir(
    output_dir: str | Path, run_id: Optional[str] = None
) -> tuple[Path, str]:
    """Create a fresh run directory and return ``(run_dir, run_id)``.

    Raises ``FileExistsError`` if the directory already exists so an existing
    experiment is never overwritten.
    """
    if run_id is None:
        run_id = "run_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, run_id


def collect_metadata(
    env: Any,
    config: Dict[str, Any],
    seed: Optional[int],
    device: str,
    start_time: str,
) -> Dict[str, Any]:
    """Collect only information that is actually available."""
    spec_kwargs = {}
    if getattr(env, "spec", None) is not None:
        spec_kwargs = dict(getattr(env.spec, "kwargs", {}) or {})

    return {
        "python_version": sys.version.split()[0],
        "gymnasium_version": gym.__version__,
        "ale_py_version": ale_py.__version__,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "env_id": config.get("env_id"),
        "env_spec_kwargs": spec_kwargs,
        "action_space": str(getattr(env, "action_space", None)),
        "observation_space": str(getattr(env, "observation_space", None)),
        "seed": seed,
        "device": device,
        "start_time": start_time,
    }


class Recorder:
    """Incrementally writes config/metadata, episode CSV, and training CSV."""

    def __init__(
        self,
        run_dir: str | Path,
        run_id: str,
        config: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self._write_json("config.json", config)
        self._write_json("metadata.json", metadata)

        self._episode_file = self._open_csv("episode_log.csv", EPISODE_FIELDS)
        self._training_file = self._open_csv(
            "training_log.csv", TRAINING_FIELDS
        )

    def _write_json(self, name: str, payload: Dict[str, Any]) -> None:
        path = self.run_dir / name
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
            f.flush()

    def _open_csv(self, name: str, fields: list[str]):
        path = self.run_dir / name
        handle = open(path, "w", encoding="utf-8", newline="")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        handle.flush()
        return handle, writer

    @staticmethod
    def _value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return repr(value)
        return str(value)

    def record_episode(
        self,
        episode: int,
        global_step: int,
        episode_reward: float,
        episode_length: int,
        epsilon: float,
        rolling_mean_reward: float,
    ) -> None:
        _, writer = self._episode_file
        writer.writerow(
            {
                "run_id": self.run_id,
                "episode": int(episode),
                "global_step": int(global_step),
                "episode_reward": self._value(float(episode_reward)),
                "episode_length": int(episode_length),
                "epsilon": self._value(float(epsilon)),
                "rolling_mean_reward": self._value(float(rolling_mean_reward)),
            }
        )
        self._episode_file[0].flush()

    def record_training_step(
        self,
        global_step: int,
        epsilon: float,
        last_loss: Optional[float],
        last_q_value: Optional[float],
        learning_rate: Optional[float],
        optimization_steps: int,
        target_updates: int,
    ) -> None:
        _, writer = self._training_file
        writer.writerow(
            {
                "run_id": self.run_id,
                "global_step": int(global_step),
                "epsilon": self._value(float(epsilon)),
                "last_loss": self._value(last_loss),
                "last_q_value": self._value(last_q_value),
                "learning_rate": self._value(learning_rate),
                "optimization_steps": int(optimization_steps),
                "target_updates": int(target_updates),
            }
        )
        self._training_file[0].flush()

    def write_summary(self, summary: Dict[str, Any]) -> None:
        self._write_json("summary.json", summary)

    def close(self) -> None:
        for handle, _ in (self._episode_file, self._training_file):
            handle.close()
