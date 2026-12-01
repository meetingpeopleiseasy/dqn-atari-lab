import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

env = gym.make(
    "ALE/Breakout-v5",
    render_mode="rgb_array",
)

obs, info = env.reset(seed=42)

print("Observation shape:", obs.shape)
print("Observation dtype:", obs.dtype)
print("Action space:", env.action_space)
print("Initial frame:", env.render().shape)

for i in range(20):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print(
        f"step={i + 1}, action={action}, "
        f"reward={reward}, terminated={terminated}, "
        f"truncated={truncated}"
    )

    if terminated or truncated:
        break

env.close()
