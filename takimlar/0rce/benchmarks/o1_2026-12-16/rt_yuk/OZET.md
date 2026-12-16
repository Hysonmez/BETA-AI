# ADR-0031 yük altında gerçek zamanlılık

T3 Gemstone O1 üzerinde `scripts/board_rt_load_check.sh` ile üretildi (gerçek sensör, FIFO kipi).

**Karar: EKSİK** (geçerli karar: evet). Kalan kurallar: yok; eksik/geçersiz hücreler: yuk_cpu_varsayilan.

Çekirdek 4, çıkarım çekirdeği 3, yük çekirdekleri [0, 1, 2], hücre başına 120.0 s, RT önceliği 50.

| Hücre | Geçerli | Pencere | Geçersiz (gap) | FIFO sıf. / okuma hata / kayıp / kuyruk taşma | win p50 / p99 / max ms | kaçırılan son tarih | e2e p99 / max ms | çıkarım p99 ms | süreç / sistem CPU % |
|---|---|---|---|---|---|---|---|---|---|
| bosta_tidl_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 10.11 / 13.08 / 29.53 | 0 | 35.07 / 49.65 | 2.07 | 28.7 / 8.1 |
| bosta_tidl_rt | evet | 1406 | 0 (0) | 1 / 0 / 16 / 0 | 9.94 / 12.53 / 16.09 | 0 | 33.94 / 57.10 | 2.04 | 28.2 / 8.8 |
| yuk_tidl_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 10.07 / 28.60 / 65.65 | 0 | 49.43 / 115.74 | 8.77 | 28.6 / 83.2 |
| yuk_tidl_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.87 / 11.62 / 13.11 | 0 | 33.58 / 35.31 | 1.91 | 28.1 / 83.1 |
| bosta_cpu_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.73 / 12.03 / 25.91 | 0 | 33.82 / 62.19 | 1.73 | 28.9 / 8.4 |
| bosta_cpu_rt | evet | 1406 | 0 (0) | 1 / 0 / 17 / 0 | 9.56 / 12.01 / 16.23 | 0 | 33.39 / 50.58 | 1.62 | 28.1 / 8.1 |
| yuk_cpu_varsayilan | HAYIR | 1406 | 0 (0) | 1 / 1 / 0 / 0 | 9.44 / 29.17 / 49.35 | 0 | -679.88 / 0.00 | 2.12 | 51.1 / 88.4 |
| yuk_cpu_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.54 / 11.20 / 12.58 | 0 | 33.31 / 53.58 | 1.50 | 28.3 / 83.0 |

| Arka uç | R1 sensör | R2 geçerlilik | R3 son tarih | R4 RT kötü değil |
|---|---|---|---|---|
| tidl | geçti | geçti | geçti | geçti |
| cpu | geçti | geçti | geçti | – |

Geçersiz hücreler:
- yuk_cpu_varsayilan: G6: yük procs=3 (beklenen 3) pinned=True cpus=[0, 1, 2] elapsed=65.007

Bilgi (karara girmez): boşta hücreleri; yük altında varsayılan hücrelerin R1–R3 durumu {"yuk_tidl_varsayilan_R1_R3": {"R1": true, "R2": true, "R3": true}}.

Kural: docs/adr/0031-realtime-under-load.md. Ayrıntı: karar.json. Varsayılan canlı davranış değişmez.

Süre: 15 dk.

| Hücre | Koşu |
|---|---|
| bosta_tidl_varsayilan | tamam |
| bosta_tidl_rt | tamam |
| yuk_tidl_varsayilan | tamam |
| yuk_tidl_rt | tamam |
| bosta_cpu_varsayilan | tamam |
| bosta_cpu_rt | tamam |
| yuk_cpu_varsayilan | tamam |
| yuk_cpu_rt | tamam |
