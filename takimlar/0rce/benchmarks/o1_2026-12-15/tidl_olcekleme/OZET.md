# TIDL ↔ CPU ölçekleme (ADR-0025)

Kaynak: `olcekleme_perf.json`; ölçüm süresi 527.5 s. Sondalar eğitilmemiştir; doğruluk iddiası yoktur. Pencere başına = çağrı değeri / batch.

| Varyant | Batch | MAC/pencere | Tam devir | Koşul | TIDL p50/pencere (ms) | CPU p50/pencere (ms) | TIDL/CPU p50 | TIDL p99/pencere | CPU p99/pencere | süreç CPU/pencere TIDL | CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tmn-w-375hz-dcyf-sev-v2 | 1 | 943488 | evet | boşta | 1.1605 | 0.8717 | 1.331 | 1.3716 | 1.1350 | 0.7029 | 0.8965 |
| tmn-w-375hz-dcyf-sev-v2 | 1 | 943488 | evet | yük altında | 1.2624 | 0.9324 | 1.354 | 1.5430 | 5.5973 | 0.7402 | 1.0317 |
| w1_b1 | 1 | 446656 | evet | boşta | 0.9689 | 0.4723 | 2.051 | 2.2257 | 0.6372 | 0.6885 | 0.4915 |
| w1_b1 | 1 | 446656 | evet | yük altında | 1.0534 | 0.4866 | 2.165 | 1.3448 | 0.6364 | 0.6310 | 0.5048 |
| w1_b8 | 8 | 446656 | evet | boşta | 0.2718 | 0.3472 | 0.783 | 0.3017 | 0.4308 | 0.0800 | 0.3645 |
| w1_b8 | 8 | 446656 | evet | yük altında | 0.2896 | 0.3412 | 0.849 | 0.3261 | 0.3804 | 0.0873 | 0.3428 |
| w1_b32 | 32 | 446656 | evet | boşta | 0.1981 | 0.3272 | 0.606 | 0.2502 | 0.3502 | 0.0267 | 0.3281 |
| w1_b32 | 32 | 446656 | evet | yük altında | 0.2032 | 0.3250 | 0.625 | 0.3800 | 0.3333 | 0.0287 | 0.3255 |
| w2_b1 | 1 | 1614208 | evet | boşta | 0.9415 | 1.3156 | 0.716 | 1.0945 | 1.6483 | 0.5911 | 1.3364 |
| w2_b1 | 1 | 1614208 | evet | yük altında | 1.0378 | 1.3944 | 0.744 | 1.3119 | 8.5940 | 0.6519 | 1.4816 |
| w2_b8 | 8 | 1614208 | evet | boşta | 0.2836 | 1.0112 | 0.280 | 0.3110 | 1.0738 | 0.0817 | 1.0116 |
| w2_b8 | 8 | 1614208 | evet | yük altında | 0.2975 | 1.0126 | 0.294 | 0.3304 | 2.5618 | 0.0910 | 1.0231 |
| w2_b32 | 32 | 1614208 | evet | boşta | 0.2077 | 0.9485 | 0.219 | 0.2680 | 1.1307 | 0.0269 | 0.9586 |
| w2_b32 | 32 | 1614208 | evet | yük altında | 0.2114 | 0.9459 | 0.223 | 0.3856 | 2.2197 | 0.0293 | 0.9509 |
| w4_b1 | 1 | 6112000 | evet | boşta | 0.9501 | 4.4411 | 0.214 | 1.1320 | 5.1358 | 0.5926 | 4.4717 |
| w4_b1 | 1 | 6112000 | evet | yük altında | 1.0252 | 4.4164 | 0.232 | 1.2689 | 12.3463 | 0.6339 | 4.4411 |
| w4_b8 | 8 | 6112000 | evet | boşta | 0.3094 | 3.6290 | 0.085 | 0.3404 | 4.1477 | 0.0816 | 3.6679 |
| w4_b8 | 8 | 6112000 | evet | yük altında | 0.3282 | 3.7109 | 0.088 | 0.9984 | 8.7504 | 0.0987 | 3.7006 |
| w4_b32 | 32 | 6112000 | evet | boşta | 0.2311 | 3.4745 | 0.067 | 0.2392 | 4.0837 | 0.0254 | 3.5233 |
| w4_b32 | 32 | 6112000 | evet | yük altında | 0.2363 | 3.5493 | 0.067 | 0.3151 | 4.8925 | 0.0285 | 3.5654 |
| w8_b1 | 1 | 23758336 | evet | boşta | 0.9833 | 15.1673 | 0.065 | 1.1831 | 16.3715 | 0.5900 | 15.1789 |
| w8_b1 | 1 | 23758336 | evet | yük altında | 1.0991 | 15.0398 | 0.073 | 6.7275 | 15.5770 | 0.7046 | 15.0541 |
| w8_b8 | 8 | 23758336 | evet | boşta | 0.3638 | 14.3903 | 0.025 | 0.4001 | 15.2992 | 0.0827 | 14.4097 |
| w8_b8 | 8 | 23758336 | evet | yük altında | 0.3828 | 14.3467 | 0.027 | 0.8646 | 27.4745 | 0.0954 | 14.3971 |
| w8_b32 | 32 | 23758336 | evet | boşta | 0.2875 | 14.3083 | 0.020 | 0.2963 | 14.3344 | 0.0254 | 14.2780 |
| w8_b32 | 32 | 23758336 | evet | yük altında | 0.2906 | 14.4286 | 0.020 | 0.3097 | 15.6617 | 0.0276 | 14.2968 |

**Birincil (boşta): kesişim var** (uygun sonda 12/12). MAC kesişimi (batch 1): {'id': 'w2_b1', 'macs_per_window': 1614208}; batch kesişimi: {'x1': 8, 'x2': 1, 'x4': 1, 'x8': 1}; kazanan: ['w1_b32', 'w1_b8', 'w2_b1', 'w2_b32', 'w2_b8', 'w4_b1', 'w4_b32', 'w4_b8', 'w8_b1', 'w8_b32', 'w8_b8']; kaybeden: ['w1_b1']; dışarıda kalan: [].

**İkincil (yük altında): kesişim var** (uygun sonda 12/12). MAC kesişimi (batch 1): {'id': 'w2_b1', 'macs_per_window': 1614208}; batch kesişimi: {'x1': 8, 'x2': 1, 'x4': 1, 'x8': 1}; kazanan: ['w1_b32', 'w1_b8', 'w2_b1', 'w2_b32', 'w2_b8', 'w4_b1', 'w4_b32', 'w4_b8', 'w8_b1', 'w8_b32', 'w8_b8']; kaybeden: ['w1_b1']; dışarıda kalan: [].

TIDL ↔ CPU çıktı denetimi (tek çağrı, sabit girdi; bilgi amaçlı, ön kayıttan sonra eklendi, kesişim kararına girmez). Slot kaydırma farkı: aynı pencere batch içinde bir sıra kaydırılınca TIDL çıktısının en büyük değişimi (batch 1'de yok).

| Varyant | Batch | maks. fark | maks. fark / CPU logit aralığı | argmax uyumu | slot kaydırma farkı |
|---|---|---|---|---|---|
| w1_b1 | 1 | 0.0562 | 0.234 | 1.000 | - |
| w1_b8 | 8 | 0.1214 | 0.460 | 1.000 | 0.1158 |
| w1_b32 | 32 | 0.5489 | 2.012 | 0.531 | 0.7999 |
| w2_b1 | 1 | 0.0058 | 0.160 | 1.000 | - |
| w2_b8 | 8 | 0.0148 | 0.254 | 0.875 | 0.0099 |
| w2_b32 | 32 | 0.3119 | 5.188 | 0.500 | 0.5322 |
| w4_b1 | 1 | 0.0231 | 0.126 | 1.000 | - |
| w4_b8 | 8 | 0.0565 | 0.266 | 1.000 | 0.0563 |
| w4_b32 | 32 | 0.2667 | 1.231 | 0.750 | 0.4152 |
| w8_b1 | 1 | 0.0266 | 0.175 | 1.000 | - |
| w8_b8 | 8 | 0.0402 | 0.237 | 1.000 | 0.0398 |
| w8_b32 | 32 | 0.3479 | 1.982 | 0.656 | 0.5665 |

Grafik: `oran_grafigi.png` (kartta matplotlib yok; aynı `olcekleme_perf.json`'dan bilgisayarda `scaling_grid.py report` ile üretildi, özet JSON kartınkiyle aynı).
