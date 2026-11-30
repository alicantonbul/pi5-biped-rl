**English** | [Türkçe](README.tr.md)

# Pi 5 Bipedal Robot — DRL Locomotion Lab

End-to-end Deep Reinforcement Learning (**MuJoCo + Gymnasium + Stable-Baselines3 PPO**) development repository targeting a custom 10-DoF bipedal robot. All training runs are executed headless on a **Raspberry Pi 5 (4 GB RAM, Ubuntu 24.04 Server)** and evaluated in 3D on an Ubuntu Desktop workstation.

## Gait Comparison (v1 vs. v2)

| v1 Baseline (Default Reward — Single-Leg Hopping) | v2 Reward Shaping (Alternating Bipedal Gait) |
| :---: | :---: |
| ![v1 baseline hopping](assets/v1_baseline_hopping.gif) | *In progress (`01b`)* |

## Project Roadmap
- [x] **01a — Pi 5 Benchmark & Reward Hacking Baseline (`Walker2d-v5`)**: 4-core headless PPO pipeline on Pi 5 and analysis of single-leg hopping exploit.
- [ ] **01b — Reward Shaping (`Walker2d-v5` v2)**: Custom Gymnasium wrapper to eliminate single-leg hopping and enforce alternating bipedal gait (v1 vs. v2 comparison).
- [ ] **02 — Custom Bipedal MJCF Model**: 3D bipedal XML skeleton with realistic mass, inertia, and torque constraints.
- [ ] **03 — Custom Gymnasium Environment**: Proprioceptive observation space, impedance control, and locomotion reward design.
- [ ] **04 — Velocity-Tracking & PS5 DualSense Teleop**: Command-conditioned locomotion (`[vx, vy, wz]`).

---

## 01 — Raspberry Pi 5 Benchmark & Reward Hacking (`Walker2d-v5`)

### Hardware & Training Setup
* **Training Node:** Raspberry Pi 5 (4 GB RAM, headless Ubuntu 24.04 Server, CPU-only)
* **Parallelization:** `SubprocVecEnv` (`n_envs=4`) with thread pinning (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) and `torch.set_num_threads(4)`
* **Policy Architecture:** `[64, 64]` Tanh MLP (separate Actor `pi` and Critic `vf`) with `VecNormalize`

### v1 Baseline Results (Default Gymnasium Reward)

| Metric | v1 Baseline (`v1_baseline_hopping`) |
| :--- | :--- |
| **Total Timesteps** | `800,768` (`391` iterations) |
| **Rollout Config** | `n_envs=4`, `n_steps=512` (`2,048` steps/update), `batch_size=64` |
| **Learning Rate** | Linear decay `3e-4` to `3e-5` |
| **Entropy / KL Guard** | `ent_coef=0.002`, `target_kl=0.03`, `clip_range=0.2` |
| **Throughput on Pi 5** | **~727 FPS** (completed in **18m 19s**) |
| **Final `ep_rew_mean` (1000-step cap)** | **~2,370** (peak **~2,530**), `ep_len_mean ~601` |
| **Critic Fit (`explained_variance`)** | **0.97 – 0.99** |
| **Observed Gait** | High-speed **single-leg hopping** (left leg kept idle for balance) |

### Key Finding: Reward Hacking
The training metrics converged cleanly (`approx_kl ~0.008–0.015`, `std: 1.0 to 0.392`), yet visual inspection revealed that the policy exploited `Walker2d-v5`'s default reward (`healthy_reward + forward_velocity - 0.001 * ctrl_cost`). Because alternating foot contact and symmetry are not explicitly rewarded, PPO discovered that hopping rapidly on one leg is easier to stabilize than coordinating two alternating legs.

**Next Experiment (`v2_bipedal_gait`):** Introduce a custom Gymnasium wrapper adding symmetry/alternating-contact shaping and posture penalties, then compare v1 vs. v2 side by side.

---

### How to Run the Pretrained v1 Model
Pretrained weights (`walker2d_ppo.zip`) and observation normalization stats (`walker2d_vecnorm.pkl`) are included so you can visualize the hopping policy immediately:

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 eval_baseline.py

To retrain from scratch on Raspberry Pi 5 (headless):

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 train_baseline.py
