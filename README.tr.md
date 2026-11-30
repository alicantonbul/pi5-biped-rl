[English](README.md) | **Türkçe**

# Pi 5 Bipedal Robot — DRL Hareket (Locomotion) Laboratuvarı

## Proje Özeti
Bu depo, sıfırdan geliştirilen 10 eklemli iki bacaklı (bipedal) bir robota yürümeyi ve dengede kalmayı öğretme sürecinin açık mühendislik günlüğüdür. Geleneksel robotikte her eklemin açısı ve adım sırası mühendis tarafından elle kodlanırken, bu projede **Derin Pekiştirmeli Öğrenme (DRL)** yaklaşımı kullanılıyor: robot, fizik kurallarının birebir işlediği sanal bir simülasyon ortamında (MuJoCo) yüz binlerce kez yürümeyi deneyerek, düşerek ve dengede kaldığı her an puan toplayarak kendi yürüme reflekslerini sıfırdan öğreniyor.

Projenin bir diğer ayırt edici yanı, yapay zeka eğitimlerinin büyük sunucu ekran kartları yerine, ileride robotun üzerinde taşınacak olan 4 GB RAM'li **Raspberry Pi 5** üzerinde gerçekleştirilmesidir. Bu depo yalnızca bitmiş bir sonucu değil, gerçek Ar-Ge sürecini adım adım belgeler: ilk aşamada (v1) standart kurallarla eğitilen robot yüksek puan almak için kural açığı bulup tek ayak üzerinde sekmeyi (*ödül sömürüsü*) seçti; sıradaki aşamalarda bu davranışı özel ödül tasarımıyla doğal yürüyüşe dönüştürüp ardından kendi 3 boyutlu bipedal robot modelimize ve gerçek donanıma aktarıyoruz.

## Yürüyüş Karşılaştırması (v1 ve v2)

| v1 Referans (Varsayılan Ödül — Tek Ayak Zıplama) | v2 Ödül Şekillendirme (İki Ayak Yürüyüş) |
| :---: | :---: |
| ![v1 tek ayak zıplama](assets/v1_baseline_hopping.gif) | *Geliştirme aşamasında (`01b`)* |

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
| **Öğrenme Oranı (Learning Rate)** | Doğrusal azalma `3e-4` → `3e-5` |
| **Entropi / KL Koruması** | `ent_coef=0.002`, `target_kl=0.03`, `clip_range=0.2` |
| **Pi 5 Üzerindeki Hız** | **~727 FPS** (**18 dk 19 sn** içinde tamamlandı) |
| **Final `ep_rew_mean` (1000 adım sınırı)** | **~2.370** (tepe **~2.530**), `ep_len_mean ~601` |
| **Critic Uyumu (`explained_variance`)** | **0.97 – 0.99** |
| **Gözlemlenen Yürüyüş** | Yüksek hızlı **tek ayak zıplama** (sol bacak denge için pasif kalıyor) |

### Temel Mühendislik Bulgusu: Ödül Sömürüsü (Reward Hacking)
Eğitim metrikleri son derece temiz yakınsadı (`approx_kl ~0.008–0.015`, `std: 1.0 → 0.392`), ancak 3D görsel incelemede modelin `Walker2d-v5`'in varsayılan ödül fonksiyonunu (`healthy_reward + forward_velocity - 0.001 * ctrl_cost`) sömürdüğü görüldü. İki ayağın sırayla yere basması ve simetri açıkça ödüllendirilmediği için PPO, iki bacağı koordine etmek yerine tek ayak üzerinde hızla sekmenin dengede kalmak açısından daha kolay olduğunu keşfetti.

**Sıradaki Deney (`v2_bipedal_gait`):** Simetri, sırayla adım atma ve gövde dikliği kuralları ekleyen özel bir Gymnasium sarıcısı (wrapper) yazılıp v1 ile v2 yan yana kıyaslanacak.

---

### Eğitilmiş v1 Modelini Çalıştırma
Eğitilmiş ağırlıklar (`walker2d_ppo.zip`) ve normalizasyon istatistikleri (`walker2d_vecnorm.pkl`) depoya dahil edilmiştir; tek ayak zıplama politikasını hemen 3D izleyebilirsiniz:

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 eval_baseline.py

Raspberry Pi 5 üzerinde sıfırdan yeniden eğitmek için:

    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 train_baseline.py
