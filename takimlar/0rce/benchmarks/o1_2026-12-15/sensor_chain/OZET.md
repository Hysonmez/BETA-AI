# ADR-0023 sensör zinciri kart denetimi (2026-12-15)

Bu klasördeki dosyalar T3 Gemstone O1 üzerinde `scripts/board_chain_check.sh` ile üretildi (kart hareketsiz).

Aday: `ardupilot-1125`. Süre: 25 dk. Kural: docs/adr/0023-ardupilot-sensor-chain.md.

| Adım | Durum |
|---|---|
| ortam | tamam |
| basamak tepkisi: dlpf | tamam |
| basamak tepkisi: ardupilot-1125 | tamam |
| basamak tepkisi: ardupilot-375 | tamam |
| dinlenme: dlpf (600 s, CPU referansı) | tamam |
| dinlenme: ardupilot-1125 (600 s, aday) | HATA (kod 3) |
| öğren + öz-test 8 Hz: ardupilot-1125 | tamam |
| dinlenme: ardupilot-375 (180 s, bilgi) | tamam |
| karar (ADR-0023 kural 2) | HATA (kod 3) |

Ayrıntı: karar.json (kontroller, dinlenme ölçüleri, basamak tepkisi). Basamak tepkisi "öz-test eyleyicisi
dâhil tüm zincir"dir. Sınıflandırıcı doğruluğu kartta ölçülmez (etiketli titreşim yok).
