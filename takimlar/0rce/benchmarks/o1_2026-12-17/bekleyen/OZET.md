# Bekleyen kart denetimleri (2026-12-17)

T3 Gemstone O1 üzerinde `scripts/board_pending.sh` ile sırayla çalıştırıldı.

Durum: tamam. Toplam süre: 32 dk. Kalan/çalışmayan adım: 1.

| Adım | ADR | Çıkış kodu | Süre (dk) | Çıktı |
|---|---|---|---|---|
| chain_v2 | ADR-0027 | atlandi |  |  |
| sensor_fault | ADR-0029 | 1 | 8 | takimlar/0rce/benchmarks/o1_2026-12-17/sensor_ariza |
| consistency | ADR-0030 | 0 | 8 | takimlar/0rce/benchmarks/o1_2026-12-17/tutarlilik |
| rt_load | ADR-0031 | 0 | 17 | takimlar/0rce/benchmarks/o1_2026-12-17/rt_yuk |

---

## ADR-0029 canlı sensör arızası enjeksiyonu (2026-12-17)

Bu klasördeki dosyalar T3 Gemstone O1 üzerinde `scripts/board_sensor_fault_check.sh` ile üretildi (kart hareketsiz).

**Enjekte edilen arızalar simülasyon verisidir:** gerçek IMU örneklerine okunduktan sonra yazılımda eklendi
(kaynak `+inject`, günlükte `simule`). Fiziksel sensör arızası değildir.

Süre: 7 dk. Kural: docs/adr/0029-live-sensor-fault-injection.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| canlı koşu: dört enjekte arıza (SİMÜLASYON VERİSİ) | tamam |
| karar (ADR-0029 K1-K4) | HATA (kod 1) |

Ayrıntı: karar.json (K1 neden ve gecikme, K2 dönüş, K3 dinlenme alarmları, K4 etiketler).

---

## ADR-0030 dinlenme tutarlılığı (2026-12-17)

T3 Gemstone O1 üzerinde `scripts/board_consistency_check.sh` ile üretildi (gerçek sensör, ozet.json simulated=false; kart hareketsiz, enjeksiyon yok).

Dinlenme: 480 s. Durum: tamam.
Ayrıntı: ozet.json (bayrak açılışları, son tutarlılık görüntüsü, sıcaklık aralığı), konsol.txt.
Kural ve eşikler: docs/adr/0030-rest-cross-sensor-consistency.md (bu koşu karara girmez).

---

## ADR-0031 yük altında gerçek zamanlılık

T3 Gemstone O1 üzerinde `scripts/board_rt_load_check.sh` ile üretildi (gerçek sensör, FIFO kipi).

**Karar: GEÇTİ** (geçerli karar: evet). Kalan kurallar: yok; eksik/geçersiz hücreler: yok.

Çekirdek 4, çıkarım çekirdeği 3, yük çekirdekleri [0, 1, 2], hücre başına 120.0 s, RT önceliği 50.

| Hücre | Geçerli | Pencere | Geçersiz (gap) | FIFO sıf. / okuma hata / kayıp / kuyruk taşma | win p50 / p99 / max ms | kaçırılan son tarih | e2e p99 / max ms | çıkarım p99 ms | süreç / sistem CPU % |
|---|---|---|---|---|---|---|---|---|---|
| bosta_tidl_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 10.11 / 13.02 / 22.32 | 0 | 34.49 / 43.95 | 2.00 | 29.6 / 9.3 |
| bosta_tidl_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.99 / 12.15 / 13.71 | 0 | 34.21 / 51.41 | 1.89 | 29.0 / 8.3 |
| yuk_tidl_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 10.24 / 16.78 / 40.72 | 0 | 36.41 / 64.62 | 3.61 | 29.5 / 83.4 |
| yuk_tidl_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.92 / 11.66 / 14.59 | 0 | 34.03 / 52.36 | 1.83 | 28.9 / 83.2 |
| bosta_cpu_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.76 / 13.09 / 17.50 | 0 | 34.25 / 55.80 | 1.68 | 29.7 / 8.7 |
| bosta_cpu_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.57 / 11.81 / 13.23 | 0 | 33.71 / 34.16 | 1.58 | 29.0 / 8.0 |
| yuk_cpu_varsayilan | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.75 / 14.64 / 37.05 | 0 | 35.36 / 51.10 | 2.44 | 29.6 / 83.4 |
| yuk_cpu_rt | evet | 1406 | 0 (0) | 0 / 0 / 0 / 0 | 9.52 / 11.14 / 12.14 | 0 | 33.62 / 50.19 | 1.49 | 29.1 / 83.0 |

| Arka uç | R1 sensör | R2 geçerlilik | R3 son tarih | R4 RT kötü değil |
|---|---|---|---|---|
| tidl | geçti | geçti | geçti | geçti |
| cpu | geçti | geçti | geçti | geçti |

Bilgi (karara girmez): boşta hücreleri; yük altında varsayılan hücrelerin R1–R3 durumu {"yuk_tidl_varsayilan_R1_R3": {"R1": true, "R2": true, "R3": true}, "yuk_cpu_varsayilan_R1_R3": {"R1": true, "R2": true, "R3": true}}.

Kural: docs/adr/0031-realtime-under-load.md. Ayrıntı: karar.json. Varsayılan canlı davranış değişmez.

Süre: 16 dk.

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
