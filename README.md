**English** | [Türkçe](README.tr.md)

# Pi 5 Bipedal Robot — DRL Locomotion Lab

End-to-end Deep Reinforcement Learning (**MuJoCo + Gymnasium + Stable-Baselines3 PPO**) development repository targeting a custom 10-DoF bipedal robot. All training runs are executed headless on a **Raspberry Pi 5 (4 GB RAM, Ubuntu 24.04 Server)** and evaluated in 3D on an Ubuntu Desktop workstation.

## Gait Comparison (v1 vs. v2)

| v1 Baseline (Default Reward — Single-Leg Hopping) | v2 Reward Shaping (Alternating Bipedal Gait) |
| :---: | :---: |
| ![v1 baseline hopping](assets/v1_baseline_hopping.gif) | ![v2 bipedal gait](assets/v2_bipedal_gait.gif) |

## Project Roadmap
- [x] **01a — Pi 5 Benchmark & Reward Hacking Baseline (`Walker2d-v5`)**: 4-core headless PPO pipeline on Pi 5 and analysis of single-leg hopping exploit.
- [x] **01b — Reward Shaping (`Walker2d-v5` v2)**: Custom Gymnasium wrapper (`BipedalGaitWrapper`) to eliminate single-leg hopping and achieve a smoother, upright bipedal gait.
- [ ] **02 — Custom Bipedal MJCF Model**: 3D bipedal XML skeleton with realistic mass, inertia, and torque constraints.
- [ ] **03 — Custom Gymnasium Environment**: Proprioceptive observation space, impedance control, and locomotion reward design.
- [ ] **04 — Velocity-Tracking & PS5 DualSense Teleop**: Command-conditioned locomotion (`[vx, vy, wz]`).

---

## 01 — Raspberry Pi 5 Benchmark & Reward Shaping (`Walker2d-v5`)

### Hardware & Shared Training Setup
To keep the `v1` vs. `v2` experiment a clean controlled A/B test, both policies share the exact same hardware, network architecture, and PPO hyperparameters—only the per-step reward function changes.

* **Training Node:** Raspberry Pi 5 (4 GB RAM, headless Ubuntu 24.04 Server, CPU-only)
* **Parallelization:** `SubprocVecEnv` (`n_envs=4`) with thread pinning (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) and `torch.set_num_threads(4)`
* **Policy Architecture:** `[64, 64]` Tanh MLP (separate Actor `pi` and Critic `vf`) with `VecNormalize`
* **PPO Config:** `800k` timesteps, `n_steps=512` (`2,048` steps/update), `batch_size=64`, `n_epochs=10`, linear LR decay `3e-4` → `3e-5`, `ent_coef=0.002`, `target_kl=0.03`, `clip_range=0.2`

### Controlled A/B Comparison (`v1` vs. `v2`)

| Aspect | v1 Baseline (`v1_baseline_hopping`) | v2 Reward Shaping (`v2_bipedal_gait`) |
| :--- | :--- | :--- |
| **Wrapper** | None (default `Walker2d-v5`) | `BipedalGaitWrapper` (`reward_wrapper.py`) |
| **Alive Bonus** | `1.0` | `0.5` (discourages standing still) |
| **Forward Velocity Term** | Uncapped `vx` | Capped `1.2 * min(vx, 2.0)` (removes sprint-hopping incentive) |
| **Vertical Bounce Penalty** | None | `-0.25 * vz^2` (suppresses hopping & hard landings) |
| **Torso Pitch Penalty** | None | `-0.5 * theta^2` (enforces upright posture) |
| **Control Effort Penalty** | `-0.001 * sum(a^2)` | `-0.01 * sum(a^2)` (10x stronger; dampens joint flailing) |
| **Observed Gait** | High-speed **single-leg hopping** (left leg idle) | Controlled, upright **alternating bipedal gait** |

### Key Finding 1 (`01a`): Reward Hacking
In `v1`, training metrics converged cleanly on the Pi 5 (**~727 FPS**, completed in **18m 19s**, final `ep_rew_mean ~2,370`, `explained_variance 0.97–0.99`), yet 3D inspection revealed that PPO exploited `Walker2d-v5`'s default reward (`healthy_reward + vx - 0.001 * sum(a^2)`). Because neither vertical oscillation nor posture was penalized, hopping rapidly on one leg proved easier to stabilize than coordinating two alternating legs.

### Key Finding 2 (`01b`): Minimal Kinematic Reward Shaping
Without touching the underlying MuJoCo physics, replacing the default reward via `BipedalGaitWrapper` eliminated the hopping exploit in a single `800k`-step run:

    r = alive_bonus + 1.2 * min(vx, 2.0) - 0.25 * (vz ** 2) - 0.5 * (theta ** 2) - 0.01 * sum(action ** 2)

Capping forward speed at `2.0 m/s` removed the incentive to launch into ballistic hops, while penalizing vertical velocity (`vz`), torso lean (`theta`), and excessive torque (`10x` higher control cost) guided PPO toward an upright, alternating bipedal stride.

---

### Setup & How to Run

Clone the repository and install dependencies:

    git clone https://github.com/alicantonbul/pi5-biped-rl.git
    cd pi5-biped-rl
    pip install -r requirements.txt

Visualize the pretrained **v1** hopping baseline or **v2** bipedal gait policy in 3D:

    # v1 baseline (single-leg hopping)
    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 eval_baseline.py

    # v2 reward-shaped (alternating bipedal gait)
    cd 01_hardware_benchmark/v2_bipedal_gait
    python3 eval_v2.py

Retrain from scratch on Raspberry Pi 5 (headless):

    # v1 baseline
    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 train_baseline.py

    # v2 reward-shaped
    cd 01_hardware_benchmark/v2_bipedal_gait
    python3 train_v2.py