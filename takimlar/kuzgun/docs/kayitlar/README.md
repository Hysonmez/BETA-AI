# Kartın gürültü kayıtları

Uzaktan erişim kartlarının kendi ICM-20948 ivmeölçerinden `src/araclar/imu_kaydet.py` ile alınan ham kayıtlar.
Kişisel veri içermez: yalnızca masadaki kartın titreşimi. Tam SHA-256 özetleri ve ayrıntılar `sha256.json` dosyasında.
Bu veri depo lisansı (MIT) kapsamındadır.

| Oturum | Kart | Başlangıç | Süre | Örnek | FIFO taşması | SHA-256 (ilk 16) | Kullanım |
|---|---|---|---|---|---|---|---|
| A | o1-01 | 17.12.2026 22:49 | 45.0 dk | 276.487 | 3 | `0dc2a8abf45ab49a…` | eğitim (ilk %80) ve geliştirme (son %20) gürültüsü; dosya burada |
| B | o1-01 | 17.12.2026 23:35 | 66.7 dk | 409.140 | 5 | `a222f387fe5ba9b7…` | test seti gürültüsü; ham dosyanın kendisi `test-seti/surekli/imu_b_kesintisiz.npz` (aynı SHA-256; 5 kısa boşluk tarama sırasında atlanır), test pencereleri de bu kayıttan |
| C | o1-03 | 18.12.2026 08:54 | 75.0 dk | 466.105 | 0 | `5ebf80ac62b3299a…` | kör ölçüm (kayıt, model `3ed12fc`'de dondurulduktan sonra alındı); sonra model 3 denemesinde ve provalarda da kullanıldı; dosya burada |
| D | o1-03 | 18.12.2026 10:17 | 88.0 dk | 546.761 | 0 | `67e79f31c716e067…` | kör ölçüm; dosya burada |
| E | o1-05 | 18.12.2026 19:01 | 90.0 dk | 558.807 | 0 | `0bff4291750dcb50…` | kör sınama (README'deki önceden yazılmış plan); dosya burada |

- Dosya biçimi: `zaman_sn` [N], `ivme_mg` [N, 3], `odr_hz`, `meta` (oturum, aygıt, ayarlar).
- Kör ölçümü yeniden üretmek (CPU yeter, kart gerekmez; takım klasöründen):

  ```bash
  PYTHONPATH=src python3 training/surekli_alarm.py --saglayici cpu \
      --kayit docs/kayitlar/imu_C_20261218_085432.npz docs/kayitlar/imu_D_20261218_101738.npz docs/kayitlar/imu_E_20261218_190110.npz \
      --kaydirma 0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09
  ```
