[English](README.md) | **Türkçe**

# Pi 5 Bipedal Robot — DRL Hareket (Locomotion) Laboratuvarı

Özel tasarım 10-DoF (10 serbestlik dereceli) bipedal bir robot için uçtan uca Derin Pekiştirmeli Öğrenme (**MuJoCo + Gymnasium + Stable-Baselines3 PPO**) geliştirme deposu. Tüm eğitimler **Raspberry Pi 5 (4 GB RAM, Ubuntu 24.04 Server)** üzerinde ekransız (headless) olarak koşturulur ve Ubuntu Masaüstü istasyonunda 3D olarak değerlendirilir.

## Proje Yol Haritası
- [x] **01a — Pi 5 Donanım Testi ve Ödül Sömürüsü Referansı (`Walker2d-v5`)**: Pi 5 üzerinde 4 çekirdekli headless PPO hattı ve tek ayakla zıplama (reward hacking) analizi.
- [ ] **01b — Ödül Şekillendirme (`Walker2d-v5` v2)**: Tek ayakla zıplamayı engelleyip iki ayağı sırayla kullandıran özel Gymnasium sarıcısı (v1 ve v2 karşılaştırması).
- [ ] **02 — Özel Bipedal MJCF Modeli**: Gerçekçi kütle, atalet ve tork sınırlarına sahip 3D bipedal XML iskeleti.
- [ ] **03 — Özel Gymnasium Ortamı**: Propriyoseptif gözlem uzayı, empedans kontrolü ve yürüyüş ödül tasarımı.
- [ ] **04 — Hız Takibi ve PS5 DualSense Teleop**: Komut tabanlı yürüyüş kontrolü (`[vx, vy, wz]`).

---

## 01 — Raspberry Pi 5 Donanım Testi ve Ödül Sömürüsü (`Walker2d-v5`)

### Donanım ve Eğitim Kurulumu
* **Eğitim Düğümü:** Raspberry Pi 5 (4 GB RAM, headless Ubuntu 24.04 Server, yalnızca CPU)
* **Paralelleştirme:** İş parçacığı sabitlemesi (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) ve `torch.set_num_threads(4)` ile `SubprocVecEnv` (`n_envs=4`)
* **Ağ Mimarisi:** `VecNormalize` ile `[64, 64]` Tanh MLP (ayrı Actor `pi` ve Critic `vf` ağları)

### v1 Referans (Baseline) Sonuçları (Varsayılan Gymnasium Ödülü)

| Metrik | v1 Baseline (`v1_baseline_hopping`) |
| :--- | :--- |
| **Toplam Adım Sayısı** | `800.768` (`391` iterasyon) |
| **Veri Toplama (Rollout) Ayarı** | `n_envs=4`, `n_steps=512` (güncelleme başı `2.048` adım), `batch_size=64` |
| **Öğrenme Oranı (Learning Rate)** | Doğrusal azalma `3e-4` -> `3e-5` |
| **Entropi / KL Koruması** | `ent_coef=0.002`, `target_kl=0.03`, `clip_range=0.2` |
| **Pi 5 Üzerindeki Hız** | **~727 FPS** (**18 dk 19 sn** içinde tamamlandı) |
| **Final `ep_rew_mean` (1000 adım sınırı)** | **~2.370** (tepe **~2.530**), `ep_len_mean ~601` |
| **Critic Uyumu (`explained_variance`)** | **0.97 – 0.99** |
| **Gözlemlenen Yürüyüş** | Yüksek hızlı **tek ayak zıplama** (sol bacak denge için pasif kalıyor) |

### Temel Mühendislik Bulgusu: Ödül Sömürüsü (Reward Hacking)
Eğitim metrikleri son derece temiz yakınsadı (`approx_kl ~0.008–0.015`, `std: 1.0 -> 0.392`), ancak 3D görsel incelemede modelin `Walker2d-v5`'in varsayılan ödül fonksiyonunu (`healthy_reward + forward_velocity - 0.001 * ctrl_cost`) sömürdüğü görüldü. İki ayağın sırayla yere basması ve simetri açıkça ödüllendirilmediği için PPO, iki bacağı koordine etmek yerine tek ayak üzerinde hızla sekmenin dengede kalmak açısından daha kolay olduğunu keşfetti.

**Sıradaki Deney (`v2_bipedal_gait`):** Simetri, sırayla adım atma ve gövde dikliği kuralları ekleyen özel bir Gymnasium sarıcısı (wrapper) yazılıp v1 ile v2 yan yana kıyaslanacak.

---

### Eğitilmiş v1 Modelini Çalıştırma
Eğitilmiş ağırlıklar (`walker2d_ppo.zip`) ve normalizasyon istatistikleri (`walker2d_vecnorm.pkl`) depoya dahil edilmiştir; tek ayak zıplama politikasını hemen 3D izleyebilirsiniz:

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 eval_baseline.py

Raspberry Pi 5 üzerinde sıfırdan yeniden eğitmek için:

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 train_baseline.py
