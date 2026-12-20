# ADR-0029 canlı sensör arızası enjeksiyonu (2026-12-18)

Bu klasördeki dosyalar T3 Gemstone O1 üzerinde `scripts/board_sensor_fault_check.sh` ile üretildi (kart hareketsiz).

**Enjekte edilen arızalar simülasyon verisidir:** gerçek IMU örneklerine okunduktan sonra yazılımda eklendi
(kaynak `+inject`, günlükte `simule`). Fiziksel sensör arızası değildir.

Okuma kipi: `fifo` (CLI varsayılanı, ADR-0034; günlükte `identity.imu_read_mode`).

Süre: 7 dk. Kural: docs/adr/0029-live-sensor-fault-injection.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| canlı koşu: dört enjekte arıza (SİMÜLASYON VERİSİ) | tamam |
| karar (ADR-0029 K1-K4) | HATA (kod 1) |

Ayrıntı: karar.json (K1 neden ve gecikme, K2 dönüş, K3 dinlenme alarmları, K4 etiketler).
