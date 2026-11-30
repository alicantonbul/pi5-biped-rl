import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# 1. Wrap the 3D rendered environment in DummyVecEnv for VecNormalize compatibility.
#    Using .unwrapped removes the default 1,000-step (8-second) time limit for extended evaluation.
raw_env = DummyVecEnv([lambda: gym.make("Walker2d-v5", render_mode="human").unwrapped])

# 2. Load observation normalization statistics learned on Raspberry Pi 5
env = VecNormalize.load("walker2d_vecnorm.pkl", raw_env)
env.training = False      # Freeze running mean/variance during evaluation
env.norm_reward = False   # Report raw, unnormalized environment rewards

# 3. Load the trained PPO policy
model = PPO.load("walker2d_ppo", device="cpu")

obs = env.reset()
episode = 1
total_reward = 0.0

while episode <= 5:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    total_reward += reward[0]

    if done[0]:
        print(f"Episode {episode} finished | Raw Reward: {total_reward:.1f}")
        total_reward = 0.0
        episode += 1

env.close()