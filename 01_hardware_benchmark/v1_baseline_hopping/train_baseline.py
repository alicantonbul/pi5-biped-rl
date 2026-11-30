import os

# Prevent worker subprocesses from oversubscribing CPU cores (1 thread per worker)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


def linear_lr(progress_remaining: float) -> float:
    """Linearly decay learning rate from 3e-4 to 3e-5 over training."""
    return max(3e-5, 3e-4 * progress_remaining)


if __name__ == "__main__":
    # Limit PyTorch main-process policy updates to 4 CPU threads
    torch.set_num_threads(4)

    # 1. Launch 4 parallel MuJoCo environments across 4 CPU cores
    env = make_vec_env("Walker2d-v5", n_envs=4, vec_env_cls=SubprocVecEnv)

    # 2. Normalize observations and rewards from scratch
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # 3. Lightweight and stable MLP architecture for Walker2d: [64, 64]
    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )

    # 4. PPO configuration (4 envs x 512 steps = 2,048 transitions/update; divisible by batch_size=64)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        learning_rate=linear_lr,
        ent_coef=0.002,
        target_kl=0.03,
        clip_range=0.2,
        verbose=1,
        device="cpu",
        tensorboard_log="./tb_logs_v2/",
    )

    # 5. Train from scratch for 800,000 timesteps (no intermediate checkpoints)
    print("Starting 4-core Walker2d-v5 training from scratch (800k timesteps)...")
    model.learn(total_timesteps=800_000, progress_bar=True)

    # 6. Save final policy weights and normalization statistics
    model.save("walker2d_ppo")
    env.save("walker2d_vecnorm.pkl")
    print("Training complete: saved walker2d_ppo.zip and walker2d_vecnorm.pkl")

    env.close()