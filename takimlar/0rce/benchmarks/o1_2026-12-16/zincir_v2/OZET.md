# ADR-0027 sensör zinciri v2 kart denetimi (2026-12-16)

Bu klasördeki dosyalar T3 Gemstone O1 üzerinde `scripts/board_chain_v2_check.sh` ile üretildi (kart hareketsiz).

Aday: `ardupilot-1125` v2, seçilen ayar: SPI 1000000 Hz, boşaltma 12 çerçeve (secim.json).
Süre: 26 dk. Kural: docs/adr/0027-sensor-chain-v2.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| A. ön koşu + ayar seçimi (ADR-0027) | tamam |
| B. dinlenme: dlpf (600 s, CPU referansı) | HATA (kod 3) |
| C. dinlenme: ardupilot-1125 v2, SPI 1000000 Hz, boşaltma 12 (600 s, aday) | tamam |
| D. öğren + öz-test 8 Hz: ardupilot-1125 v2 | HATA (kod 3) |
| E. karar (ADR-0027: ADR-0023 kural 2 + v2/ayar) | HATA (kod 3) |

Ayrıntı: karar.json (kontroller, dinlenme ölçüleri, ön koşu seçimi, FIFO olayları). Sınıflandırıcı
doğruluğu kartta ölçülmez (etiketli titreşim yok).
