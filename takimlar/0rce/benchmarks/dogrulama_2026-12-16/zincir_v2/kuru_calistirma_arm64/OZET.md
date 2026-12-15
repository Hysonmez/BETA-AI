# ADR-0027 sensör zinciri v2 kart denetimi (2026-12-15)

**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**

Aday: `ardupilot-1125` v2, seçilen ayar: SPI 1000000 Hz, boşaltma 8 çerçeve (secim.json).
Süre: 3 dk. Kural: docs/adr/0027-sensor-chain-v2.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| A. ön koşu + ayar seçimi (ADR-0027) | tamam |
| B. dinlenme: dlpf (60 s, CPU referansı) | tamam |
| C. dinlenme: ardupilot-1125 v2, SPI 1000000 Hz, boşaltma 8 (60 s, aday) | tamam |
| D. öğren + öz-test 8 Hz: ardupilot-1125 v2 | tamam |
| E. karar (ADR-0027: ADR-0023 kural 2 + v2/ayar) | tamam |

Ayrıntı: karar.json (kontroller, dinlenme ölçüleri, ön koşu seçimi, FIFO olayları). Sınıflandırıcı
doğruluğu kartta ölçülmez (etiketli titreşim yok).
