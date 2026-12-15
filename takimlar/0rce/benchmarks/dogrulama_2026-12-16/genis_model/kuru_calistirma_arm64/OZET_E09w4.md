# ADR-0026 kart denetimi: tmn-w4-375hz-dcyf-v1

**ADR-0026 (D): sonuç yok (geçerli O1 TIDL ölçümü değil)** (bilgi amaçlı; aday A–C'yi geçmedi, karar değişmez)

| Kontrol | Değer | Koşul | Sonuç |
|---|---|---|---|
| Gecikme (boşta, batch 1) | TIDL – ↔ CPU 0.3729 ms | TIDL p50 < CPU p50 (batch 1, boşta) | – |
| TIDL ↔ CPU argmax uyumu | – (n=None) | ≥ 0.98 | – |

aday kart dışı A–C kuralını geçmedi (ADR-0026 sonucu olumsuz); bu ölçüm yalnızca bilgi amaçlıdır, karar ve jüri modeli değişmez

geçerli bir O1 TIDL ölçümü yok (kuru çalıştırma, kart dışı ya da TIDL açılmadı): bu dosya ADR-0026 (D) sonucu DEĞİLDİR
