import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# 1. Create the 3D MuJoCo viewer environment with the built-in tracking camera
raw_env = DummyVecEnv([
    lambda: gym.make(
        "Walker2d-v5",
        render_mode="human",
        camera_name="track",
    )
])

# 2. Load saved v2 observation normalization stats in evaluation mode
env = VecNormalize.load("walker2d_v2_vecnorm.pkl", raw_env)
env.training = False
env.norm_reward = False

# 3. Load the trained v2 PPO policy
model = PPO.load("walker2d_v2_ppo", device="cpu")

# 4. Run continuous deterministic evaluation until the viewer window is closed
obs = env.reset()
try:
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
except KeyboardInterrupt:
    pass
finally:
    env.close()