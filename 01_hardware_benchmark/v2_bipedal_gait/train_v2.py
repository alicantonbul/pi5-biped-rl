import os

# Pin BLAS/OpenMP threads to 1 per worker process to avoid CPU oversubscription
# across the 4 cores of the Raspberry Pi 5.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from reward_wrapper import BipedalGaitWrapper


def linear_lr(progress_remaining: float) -> float:
    """Linearly decay learning rate from 3e-4 at start to a 3e-5 floor."""
    return max(3e-5, 3e-4 * progress_remaining)


if __name__ == "__main__":
    # Limit main-process PyTorch policy updates to 4 CPU threads.
    torch.set_num_threads(4)

    # 1. Launch 4 parallel MuJoCo environments wrapped with the custom gait reward.
    env = make_vec_env(
        "Walker2d-v5",
        n_envs=4,
        vec_env_cls=SubprocVecEnv,
        wrapper_class=BipedalGaitWrapper,
    )

    # 2. Maintain running mean/variance normalization for observations and shaped rewards.
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # 3. Lightweight [64, 64] Tanh MLP with separate actor (pi) and critic (vf) networks.
    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )

    # 4. PPO setup identical to v1 baseline for a controlled A/B reward comparison
    #    (4 envs x 512 steps = 2,048 transitions/update; divisible by batch_size=64).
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

    # 5. Train from scratch for 800,000 timesteps.
    model.learn(total_timesteps=800_000, progress_bar=True)

    # 6. Save final policy weights and observation normalization statistics.
    model.save("walker2d_v2_ppo")
    env.save("walker2d_v2_vecnorm.pkl")

    env.close()