import torch
from src.dqn_atari.network import DQN

model = DQN(num_actions=4)

x = torch.rand(2, 4, 84, 84)
y = model(x)

print("Input:", x.shape)
print("Output:", y.shape)

assert y.shape == (2, 4)
