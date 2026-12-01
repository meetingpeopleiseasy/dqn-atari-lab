"""The classic 2013-style Atari DQN convolutional network."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DQN(nn.Module):
    """Convolutional Q-network for ``(batch, 4, 84, 84)`` frame stacks.

    Architecture (as used by the 2013 DQN paper):

    - Conv2d(4 -> 32, kernel 8, stride 4) + ReLU
    - Conv2d(32 -> 64, kernel 4, stride 2) + ReLU
    - Conv2d(64 -> 64, kernel 3, stride 1) + ReLU
    - Flatten -> Linear(3136 -> 512) + ReLU
    - Linear(512 -> num_actions)
    """

    def __init__(self, in_channels: int = 4, num_actions: int = 4) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_actions = int(num_actions)

        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, self.num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x:
            Float tensor of shape ``(batch_size, 4, 84, 84)``.

        Returns
        -------
        torch.Tensor
            Q-values of shape ``(batch_size, num_actions)``.
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


if __name__ == "__main__":  # pragma: no cover - lightweight shape check
    model = DQN(in_channels=4, num_actions=4)
    x = torch.zeros((2, 4, 84, 84), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    print("input:", tuple(x.shape), "-> output:", tuple(y.shape))
