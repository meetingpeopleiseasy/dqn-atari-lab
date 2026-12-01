"""Checkpoint helpers with explicit semantics.

Three artifact types are supported:

* ``weights``: online/target network weights only.
* ``training_resume`` with replay: full optimizer/RNG/counter/replay state.
* ``training_resume`` without replay: warm-start (no replay buffer restored).

All writes are atomic: the payload is written to a temporary file in the same
directory and then renamed into place.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict

import torch


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_weights_checkpoint(
    path: str | Path,
    agent: Any,
    global_step: int,
    config: Dict[str, Any],
    episode_count: int | None = None,
) -> None:
    """Save a weights-only checkpoint."""
    payload = {
        "type": "weights",
        "global_step": int(global_step),
        "episode_count": (
            int(episode_count) if episode_count is not None else None
        ),
        "num_actions": int(agent.num_actions),
        "in_channels": int(agent.online.in_channels),
        "config": dict(config),
        "online_state": agent.online.state_dict(),
        "target_state": agent.target.state_dict(),
    }
    _atomic_torch_save(Path(path), payload)


def final_checkpoint_name(global_step: int, target_step: int) -> str:
    """Return the final weights checkpoint filename for a completed/failed run."""
    if int(global_step) == int(target_step):
        return f"weights_final_step_{int(global_step)}.pt"
    return f"weights_final_step_{int(global_step)}_incomplete.pt"


def load_weights_checkpoint(path: str | Path) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("type") != "weights":
        raise ValueError(
            f"{path} is not a weights checkpoint (type={payload.get('type')!r})."
        )
    return payload


def load_weights_into_agent(agent: Any, payload: Dict[str, Any]) -> None:
    agent.online.load_state_dict(payload["online_state"])
    agent.target.load_state_dict(payload["target_state"])
    agent.target.eval()


def save_resume_checkpoint(
    path: str | Path,
    agent: Any,
    counters: Dict[str, Any],
    rng_states: Dict[str, Any],
    config: Dict[str, Any],
    buffer: Any = None,
    include_replay: bool = False,
) -> None:
    """Save a training-resume checkpoint.

    If ``include_replay`` is false, the payload records that the replay buffer
    is absent; loading it is a warm-start, not a full resume.
    """
    payload = {
        "type": "training_resume",
        "replay_included": bool(include_replay),
        "config": dict(config),
        "num_actions": int(agent.num_actions),
        "in_channels": int(agent.online.in_channels),
        "online_state": agent.online.state_dict(),
        "target_state": agent.target.state_dict(),
        "optimizer_state": agent.optimizer.state_dict(),
        "counters": dict(counters),
        "rng_states": dict(rng_states),
    }
    if include_replay:
        if buffer is None:
            raise ValueError("include_replay=True requires a replay buffer.")
        payload["replay_state"] = buffer.state_dict()
    _atomic_torch_save(Path(path), payload)


def load_resume_checkpoint(path: str | Path) -> Dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("type") != "training_resume":
        raise ValueError(
            f"{path} is not a training-resume checkpoint "
            f"(type={payload.get('type')!r})."
        )
    return payload
