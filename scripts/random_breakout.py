import json
from pathlib import Path

import gymnasium as gym
import ale_py
import imageio.v2 as imageio
import numpy as np

gym.register_envs(ale_py)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
VIDEO_DIR = OUTPUT / "videos"
LOG_DIR = OUTPUT / "logs"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_STEPS = 10000
GIF_FPS = 15

env = gym.make(
    "ALE/Breakout-v5",
    render_mode="rgb_array",
)

obs, info = env.reset(seed=SEED)

# Make the random policy reproducible.
env.action_space.seed(SEED)

frames = [env.render()]
episode_reward = 0.0
episode_length = 0
terminated = False
truncated = False
RECORD_EVERY = 2

print("Starting random Breakout episode...")

while not (terminated or truncated):
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)

    episode_reward += float(reward)
    episode_length += 1

    if episode_length % RECORD_EVERY == 0 or terminated or truncated:
        frames.append(env.render())
    if episode_length % 100 == 0:
        print(
            f"Step: {episode_length}, "
            f"Reward: {episode_reward}"
        )

    if episode_length >= MAX_STEPS:
        print("Safety step limit reached.")
        break

env.close()

frames = np.asarray(frames, dtype=np.uint8)

# Save original RGB frames.
np.savez_compressed(
    OUTPUT / "random_breakout_frames.npz",
    frames=frames,
)

# Export gameplay GIF.
imageio.mimsave(
    VIDEO_DIR / "random_breakout.gif",
    frames,
    duration=1 / GIF_FPS,
    loop=0,
)

# Save episode statistics.
result = {
    "policy": "random",
    "seed": SEED,
    "episode_length": episode_length,
    "episode_reward": episode_reward,
    "terminated": bool(terminated),
    "truncated": bool(truncated),
    "safety_limit_reached": episode_length >= MAX_STEPS,
    "num_frames": len(frames),
    "frame_shape": list(frames.shape[1:]),
}

with open(LOG_DIR / "random_breakout.json", "w") as f:
    json.dump(result, f, indent=2)

print("\nEpisode finished.")
print(json.dumps(result, indent=2))
