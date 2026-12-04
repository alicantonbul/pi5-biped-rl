[English](README.md) | **Türkçe**

# Pi 5 Bipedal Robot — DRL Hareket (Locomotion) Laboratuvarı

## Proje Özeti
Bu depo, sıfırdan geliştirilen 10 eklemli iki bacaklı (bipedal) bir robota yürümeyi ve dengede kalmayı öğretme sürecinin açık mühendislik günlüğüdür. Geleneksel robotikte her eklemin açısı ve adım sırası mühendis tarafından elle kodlanırken, bu projede **Derin Pekiştirmeli Öğrenme (DRL)** yaklaşımı kullanılıyor: robot, fizik kurallarının birebir işlediği sanal bir simülasyon ortamında (MuJoCo) yüz binlerce kez yürümeyi deneyerek, düşerek ve dengede kaldığı her an puan toplayarak kendi yürüme reflekslerini sıfırdan öğreniyor.

Projenin bir diğer ayırt edici yanı, yapay zeka eğitimlerinin büyük sunucu ekran kartları yerine, ileride robotun üzerinde taşınacak olan 4 GB RAM'li **Raspberry Pi 5** üzerinde gerçekleştirilmesidir. Bu depo yalnızca bitmiş bir sonucu değil, gerçek Ar-Ge sürecini adım adım belgeler: ilk aşamada (v1) standart kurallarla eğitilen robot yüksek puan almak için kural açığı bulup tek ayak üzerinde sekmeyi (*ödül sömürüsü*) seçti; ikinci aşamada (v2) fizik motoruna dokunmadan yalnızca ödül fonksiyonunu yeniden tasarlayarak bu davranışı dik ve dengeli iki ayak yürüyüşüne dönüştürdük. Sıradaki adımlarda kendi 3 boyutlu bipedal robot modelimize ve gerçek donanıma geçiyoruz.

## Yürüyüş Karşılaştırması (v1 ve v2)

| v1 Referans (Varsayılan Ödül — Tek Ayak Zıplama) | v2 Ödül Şekillendirme (İki Ayak Yürüyüş) |
| :---: | :---: |
| ![v1 tek ayak zıplama](assets/v1_baseline_hopping.gif) | ![v2 iki ayak yürüyüş](assets/v2_bipedal_gait.gif) |

## Proje Yol Haritası
- [x] **01a — Pi 5 Donanım Testi ve Ödül Sömürüsü Referansı (`Walker2d-v5`)**: Pi 5 üzerinde 4 çekirdekli headless PPO hattı ve tek ayakla zıplama (reward hacking) analizi.
- [x] **01b — Ödül Şekillendirme (`Walker2d-v5` v2)**: Tek ayakla zıplamayı engelleyip dik ve dengeli iki ayak yürüyüşü sağlayan özel Gymnasium sarıcısı (`BipedalGaitWrapper`).
- [ ] **02 — Özel Bipedal MJCF Modeli**: Gerçekçi kütle, atalet ve tork sınırlarına sahip 3D bipedal XML iskeleti.
- [ ] **03 — Özel Gymnasium Ortamı**: Propriyoseptif gözlem uzayı, empedans kontrolü ve yürüyüş ödül tasarımı.
- [ ] **04 — Hız Takibi ve PS5 DualSense Teleop**: Komut tabanlı yürüyüş kontrolü (`[vx, vy, wz]`).

---

## 01 — Raspberry Pi 5 Donanım Testi ve Ödül Şekillendirme (`Walker2d-v5`)

### Donanım ve Ortak Eğitim Kurulumu
`v1` ile `v2` arasındaki farkı temiz bir A/B deneyi olarak ölçebilmek için her iki eğitimde de donanım, ağ mimarisi ve tüm PPO hiperparametreleri birebir sabit tutuldu; yalnızca her adımda verilen ödül fonksiyonu değiştirildi.

* **Eğitim Düğümü:** Raspberry Pi 5 (4 GB RAM, headless Ubuntu 24.04 Server, yalnızca CPU)
* **Paralelleştirme:** İş parçacığı sabitlemesi (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) ve `torch.set_num_threads(4)` ile `SubprocVecEnv` (`n_envs=4`)
* **Ağ Mimarisi:** `VecNormalize` ile `[64, 64]` Tanh MLP (ayrı Actor `pi` ve Critic `vf` ağları)
* **PPO Ayarları:** `800k` adım, `n_steps=512` (güncelleme başı `2.048` adım), `batch_size=64`, `n_epochs=10`, doğrusal öğrenme oranı `3e-4` → `3e-5`, `ent_coef=0.002`, `target_kl=0.03`, `clip_range=0.2`

### Kontrollü A/B Karşılaştırması (`v1` ve `v2`)

| Özellik | v1 Referans (`v1_baseline_hopping`) | v2 Ödül Şekillendirme (`v2_bipedal_gait`) |
| :--- | :--- | :--- |
| **Sarıcı (Wrapper)** | Yok (varsayılan `Walker2d-v5`) | `BipedalGaitWrapper` (`reward_wrapper.py`) |
| **Ayakta Kalma Ödülü** | `1.0` | `0.5` (yerinde sabit durmayı caydırır) |
| **İleri Hız Ödülü** | Sınırsız `vx` | Tavanlı `1.2 * min(vx, 2.0)` (aşırı hızlanıp zıplama teşvikini kaldırır) |
| **Dikey Zıplama Cezası** | Yok | `-0.25 * vz^2` (havaya sıçramayı ve sert inişleri cezalandırır) |
| **Gövde Eğimi Cezası** | Yok | `-0.5 * theta^2` (gövdeyi dik tutmaya zorlar) |
| **Motor Efor Cezası** | `-0.001 * sum(a^2)` | `-0.01 * sum(a^2)` (10 kat güçlü; eklem savrulmasını frenler) |
| **Gözlemlenen Yürüyüş** | Yüksek hızlı **tek ayak zıplama** (sol bacak pasif) | Kontrollü, dik **iki ayak yürüyüş** |

### Temel Bulgu 1 (`01a`): Ödül Sömürüsü (Reward Hacking)
`v1` eğitiminde Pi 5 üzerinde metrikler son derece temiz yakınsadı (**~727 FPS**, **18 dk 19 sn**, final `ep_rew_mean ~2.370`, `explained_variance 0.97–0.99`), ancak 3D görsel incelemede modelin `Walker2d-v5`'in varsayılan ödülünü (`healthy_reward + vx - 0.001 * sum(a^2)`) sömürdüğü görüldü. Dikey sıçrama ve gövde eğimi cezalandırılmadığı için PPO, iki bacağı koordine etmek yerine tek ayak üzerinde hızla sekmenin daha kolay olduğunu keşfetti.

### Temel Bulgu 2 (`01b`): Sade Kinematik Ödül Şekillendirme
MuJoCo fizik motoruna hiç dokunmadan, yalnızca `BipedalGaitWrapper` ile adım başı ödül fonksiyonunu değiştirmek tek bir `800k` adımlık eğitimde zıplama açığını kapattı:

    r = alive_bonus + 1.2 * min(vx, 2.0) - 0.25 * (vz ** 2) - 0.5 * (theta ** 2) - 0.01 * sum(action ** 2)

İleri hıza `2.0 m/s` tavan koymak kanguru gibi hızlanma motivasyonunu ortadan kaldırdı; dikey hız (`vz`), gövde eğimi (`theta`) ve `10` kat artırılmış tork cezası ise PPO'yu dik ve iki bacağını sırayla kullanan doğal bir yürüyüşe yönlendirdi.

---

### Kurulum ve Çalıştırma

Depoyu klonlayın ve gerekli paketleri kurun:

    git clone https://github.com/alicantonbul/pi5-biped-rl.git
    cd pi5-biped-rl
    pip install -r requirements.txt

Eğitilmiş **v1** tek ayak zıplama veya **v2** iki ayak yürüyüş modelini 3D olarak izleyin:

    # v1 referans (tek ayak zıplama)
    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 eval_baseline.py

    # v2 ödül şekillendirme (iki ayak yürüyüş)
    cd 01_hardware_benchmark/v2_bipedal_gait
    python3 eval_v2.py

Raspberry Pi 5 üzerinde sıfırdan yeniden eğitmek için:

    # v1 referans
    cd 01_hardware_benchmark/v1_baseline_hopping
    python3 train_baseline.py

    # v2 ödül şekillendirme
    cd 01_hardware_benchmark/v2_bipedal_gait
    python3 train_v2.py