import gymnasium as gym
import numpy as np


class BipedalGaitWrapper(gym.Wrapper):
    """
    Custom reward-shaping wrapper for Gymnasium's Walker2d-v5 environment.

    Leaves the underlying MuJoCo physics untouched and replaces the default
    per-step reward (8 ms control interval) to suppress the v1 single-leg
    hopping exploit and encourage a smoother, upright bipedal gait.
    """

    def step(self, action):
        # 1. Forward the motor torque commands to the underlying Walker2d-v5 environment.
        #    MuJoCo advances the simulation by 4 frames (frame_skip=4, dt=8 ms) and
        #    returns the updated observation vector.
        obs, _original_reward, terminated, truncated, info = self.env.step(action)

        # 2. Extract the three kinematic quantities needed for reward shaping:
        #    - info["x_velocity"]: Forward torso velocity along the x-axis (m/s)
        #    - obs[9]: Vertical torso velocity along the z-axis (m/s)
        #    - obs[1]: Torso pitch angle relative to vertical (radians; 0.0 = upright)
        forward_velocity = float(info.get("x_velocity", obs[8]))
        vertical_velocity = float(obs[9])
        torso_angle = float(obs[1])

        # 3. Positive reward terms:
        #    - Reduced alive bonus (0.5 vs. v1 default 1.0) to discourage standing still.
        alive_bonus = 0.5 if not terminated else 0.0

        #    - Velocity reward capped at 2.0 m/s: removes the incentive to accelerate
        #      to 4-5 m/s via aggressive single-leg kangaroo hopping.
        velocity_reward = 1.2 * min(forward_velocity, 2.0)

        # 4. Penalty terms:
        #    - Vertical velocity penalty: penalizes excessive upward bouncing and hard landings.
        vertical_penalty = 0.25 * (vertical_velocity ** 2)

        #    - Torso posture penalty: penalizes excessive forward/backward torso lean.
        posture_penalty = 0.5 * (torso_angle ** 2)

        #    - Control effort penalty: dampens erratic, high-torque joint flailing
        #      (10x stronger than v1's default 0.001 coefficient).
        control_penalty = 0.01 * float(np.sum(np.square(action)))

        # 5. Compute and return the shaped per-step reward for PPO.
        shaped_reward = (
            alive_bonus
            + velocity_reward
            - vertical_penalty
            - posture_penalty
            - control_penalty
        )

        return obs, shaped_reward, terminated, truncated, info