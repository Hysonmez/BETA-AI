# ADR-0029 canlı sensör arızası enjeksiyonu (2026-12-15)

**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**

**Enjekte edilen arızalar simülasyon verisidir:** gerçek IMU örneklerine okunduktan sonra yazılımda eklendi
(kaynak `+inject`, günlükte `simule`). Fiziksel sensör arızası değildir.

Süre: 7 dk. Kural: docs/adr/0029-live-sensor-fault-injection.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| canlı koşu: dört enjekte arıza (SİMÜLASYON VERİSİ) | tamam |
| karar (ADR-0029 K1-K4) | HATA (kod 1) |

Ayrıntı: karar.json (K1 neden ve gecikme, K2 dönüş, K3 dinlenme alarmları, K4 etiketler).
