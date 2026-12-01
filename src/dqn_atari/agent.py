"""A minimal plain DQN agent (online network, target network, optimizer)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .network import DQN


class DQNAgent:
    """Plain DQN agent.

    No Double DQN, Dueling, or Prioritized Replay is included. The target
    network is a frozen copy of the online network and is never optimized.

    Parameters
    ----------
    num_actions:
        Size of the discrete action space.
    in_channels:
        Number of stacked frames in the network input.
    learning_rate:
        Adam learning rate.
    gamma:
        Discount factor.
    device:
        Torch device string, or ``None`` for automatic CPU/GPU selection.
    max_grad_norm:
        Maximum gradient norm for clipping, or ``None`` to disable.
    """

    def __init__(
        self,
        num_actions: int = 4,
        in_channels: int = 4,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        device: Optional[str] = None,
        max_grad_norm: Optional[float] = 10.0,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.num_actions = int(num_actions)
        self.gamma = float(gamma)
        self.max_grad_norm = max_grad_norm

        self.online = DQN(in_channels, self.num_actions).to(self.device)
        self.target = DQN(in_channels, self.num_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=learning_rate
        )

    @property
    def learning_rate(self) -> float:
        """Current learning rate read from the optimizer's param groups."""
        return float(self.optimizer.param_groups[0]["lr"])

    def _to_tensor(self, state) -> torch.Tensor:
        """Convert a single state stack to a ``(1, C, H, W)`` float tensor."""
        if isinstance(state, np.ndarray):
            if state.dtype == np.uint8:
                tensor = torch.from_numpy(state.astype(np.float32) / 255.0)
            else:
                tensor = torch.tensor(state, dtype=torch.float32)
        else:
            tensor = state

        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.dim() != 4:
            raise ValueError(
                f"Expected state shape (C, H, W) or (1, C, H, W), "
                f"got tensor of dim {tensor.dim()}."
            )
        return tensor.to(self.device)

    @torch.no_grad()
    def select_action(self, state, epsilon: float = 0.0) -> int:
        """Select an epsilon-greedy action from a single state stack.

        ``state`` may be a uint8 NumPy array ``(C, H, W)`` or a float tensor.
        Greedy selection uses the online network under ``torch.no_grad``.
        """
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be in [0, 1].")

        if np.random.random() < float(epsilon):
            return int(np.random.randint(self.num_actions))

        self.online.eval()
        q_values = self.online(self._to_tensor(state))
        return int(q_values.argmax(dim=1).item())

    def update_target(self) -> None:
        """Copy online network weights to the frozen target network."""
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the Huber (smooth L1) TD loss for a replay minibatch.

        The target network is evaluated under ``torch.no_grad`` and receives no
        gradients. ``terminated`` (not ``truncated``) zeroes the bootstrap.
        """
        loss, _ = self.compute_loss_and_q(batch)
        return loss

    def compute_loss_and_q(
        self, batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, float]:
        """Return ``(loss, mean_online_q)`` for a replay minibatch.

        ``mean_online_q`` is the mean of all online Q-values for the batch
        states, computed before the action gather.
        """
        states = batch["states"].to(self.device)
        actions = batch["actions"].to(self.device)
        rewards = batch["rewards"].to(self.device)
        next_states = batch["next_states"].to(self.device)
        terminated = batch["terminated"].to(self.device)

        self.online.train()
        q_values = self.online(states)
        mean_online_q = float(q_values.detach().mean().item())
        q_selected = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target(next_states)
            best_next_q = next_q_values.max(dim=1).values
            targets = rewards + self.gamma * best_next_q * (1.0 - terminated)

        return F.smooth_l1_loss(q_selected, targets), mean_online_q

    def optimize(self, batch: Dict[str, torch.Tensor]) -> float:
        """Perform one optimizer step on the online network and return the loss."""
        loss, _ = self.optimize_with_stats(batch)
        return loss

    def optimize_with_stats(
        self, batch: Dict[str, torch.Tensor]
    ) -> tuple[float, float]:
        """Perform one optimizer step and return ``(loss, mean_online_q)``."""
        self.online.train()
        self.optimizer.zero_grad()
        loss, mean_online_q = self.compute_loss_and_q(batch)
        loss.backward()

        if self.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(
                self.online.parameters(), self.max_grad_norm
            )

        self.optimizer.step()
        return float(loss.item()), mean_online_q

    def state_dict(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Return both network state dicts for checkpointing convenience."""
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Dict[str, torch.Tensor]]) -> None:
        """Load online and target state dicts from a checkpoint."""
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.target.eval()
