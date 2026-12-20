# ADR-0034 FIFO varsayılan okuma kipi: kart kabul protokolü

**Karar: KALDI** (A: KALDI, B: GEÇTİ). Kaynak: kart (gerçek sensör).

| Bölüm | Karar | Ayrıntı |
|---|---|---|
| A. ADR-0029 FIFO ile yeni koşu (K1–K4 değişmeden) | KALDI | okuma kipi fifo; ADR-0029 kararı KALDI; K1 {'freeze': True, 'dropout': True, 'saturate': True, 'gyro-drift': True}; K3 once geçti {'gecersiz_pencere': 0, 'sensor_invalid_olayi': 0, 'tampon_sifirlama': 0, 'gyro_bias_drift_etkin': False}; K3 sonra KALDI {'gecersiz_pencere': 0, 'sensor_invalid_olayi': 0, 'tampon_sifirlama': 1, 'gyro_bias_drift_etkin': False} |
| B. Dinlenme öğren-izle (1800 s, FIFO) | GEÇTİ | D1 geçti; D2 geçti; D3 geçti; geçersiz 0 / 21093; anomali 0 + cihaz 0 |

Rapor (karara girmez, B):

- Süre 1798.5 s, etkin hız 375.60 Hz, `SENSOR_INVALID` olayı 0, tampon sıfırlama 4, geçersizlik nedenleri {}.
- Sürücü: FIFO sıfırlama 4 (100 s'de 0.22), hız arızası 0, okuma hatası 0, kayıp 64, geç 1, yinelenen 0, zaman damgası yeniden bağlama 0.
- `NOVEL_PATTERN` 0; çıkarım p99 1.96 ms, uçtan uca p99 38.22 ms, en yüksek RSS 60.4 MB.
- `summary.error`: yok (tür –, SensorError: hayır); öğrenme adımı: hatasız.

Kural: docs/adr/0034-fifo-default-read-mode.md. Ayrıntı: karar.json; A'nın kendi kararı sensor_ariza/karar.json (ADR-0029).

## Adımlar

T3 Gemstone O1 üzerinde `scripts/board_fifo_default_check.sh` ile üretildi (kart hareketsiz).

Toplam süre: 39 dk (tahmin ~42 dk). Ortam: ortam.txt.

| Adım | Durum |
|---|---|
| ortam | tamam |
| A: ADR-0029 FIFO ile yeni koşu (SİMÜLASYON VERİSİ enjeksiyonu) | tamam |
| B1: öğrenme (60 s) | tamam |
| B2: dinlenme izleme (1800 s) | tamam |
| karar (ADR-0034) | tamam |
